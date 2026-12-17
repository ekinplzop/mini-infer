#!/usr/bin/env python3
"""
Export a HuggingFace Llama / Qwen2 safetensors model directory to mini-infer .minf v2 format.
Includes explicit 128-byte tensor directory, 64-byte aligned payloads, IEEE CRC32 checksums,
QKV biases (for Qwen2), and tokenizer vocab/merges/special_tokens blobs.

Usage:
  python tools/export_hf.py --hf-dir models/Qwen2.5-0.5B-Instruct --out models/qwen2.5-0.5b-instruct-fp32.minf
"""

import argparse
import json
import struct
import zlib
from pathlib import Path

MAGIC = 0x464E494D  # 'MINF'
VERSION_V2 = 2
FLAG_HAS_QKV_BIAS = 1 << 0
FLAG_HAS_TOKENIZER_V2 = 1 << 1

DTYPE_FP32 = 0
DTYPE_U8 = 4


def align_up_64(n: int) -> int:
    return (n + 63) & ~63


def pack_str_list_blob(items: list[str]) -> bytes:
    parts = [struct.pack("<I", len(items))]
    for s in items:
        b = s.encode("utf-8", errors="replace")
        parts.append(struct.pack("<I", len(b)))
        parts.append(b)
    return b"".join(parts)


def export_hf_model(hf_dir: Path, out_path: Path, manifest_path: Path | None = None):
    try:
        import numpy as np
        import torch
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "export_hf.py requires 'numpy', 'torch', and 'safetensors'. "
            "Install via: pip install numpy torch safetensors"
        ) from exc

    cfg_path = hf_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {hf_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    vocab_size = int(cfg["vocab_size"])
    max_seq_len = int(cfg.get("max_position_embeddings", 2048))
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    tie_emb = 1 if cfg.get("tie_word_embeddings", False) else 0

    shards = sorted(hf_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {hf_dir}")

    tensors = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                tensors[key] = sf.get_tensor(key).to(torch.float32).numpy()

    # Collect weight tensors in clean explicit list
    export_items: list[tuple[str, int, tuple[int, ...], bytes]] = []
    has_qkv_bias = False

    def add_fp32_tensor(name: str):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        export_items.append((name, DTYPE_FP32, tuple(int(d) for d in arr.shape), arr.tobytes()))

    add_fp32_tensor("model.embed_tokens.weight")
    for l in range(n_layers):
        p = f"model.layers.{l}"
        add_fp32_tensor(f"{p}.input_layernorm.weight")
        add_fp32_tensor(f"{p}.self_attn.q_proj.weight")
        add_fp32_tensor(f"{p}.self_attn.k_proj.weight")
        add_fp32_tensor(f"{p}.self_attn.v_proj.weight")
        for bname in (
            f"{p}.self_attn.q_proj.bias",
            f"{p}.self_attn.k_proj.bias",
            f"{p}.self_attn.v_proj.bias",
        ):
            if bname in tensors:
                has_qkv_bias = True
                add_fp32_tensor(bname)
        add_fp32_tensor(f"{p}.self_attn.o_proj.weight")
        add_fp32_tensor(f"{p}.post_attention_layernorm.weight")
        add_fp32_tensor(f"{p}.mlp.gate_proj.weight")
        add_fp32_tensor(f"{p}.mlp.up_proj.weight")
        add_fp32_tensor(f"{p}.mlp.down_proj.weight")
    add_fp32_tensor("model.norm.weight")
    if not tie_emb and "lm_head.weight" in tensors:
        add_fp32_tensor("lm_head.weight")

    # Tokenizer blobs from tokenizer.json
    has_tok = 0
    tok_json = hf_dir / "tokenizer.json"
    if tok_json.exists():
        with open(tok_json, "r", encoding="utf-8") as f:
            tj = json.load(f)
        raw_vocab = tj.get("model", {}).get("vocab", {})
        added_tokens = tj.get("added_tokens", [])
        if raw_vocab:
            id_map = {int(v): k for k, v in raw_vocab.items()}
            for item in added_tokens:
                tid = int(item["id"])
                id_map[tid] = item["content"]
            vocab_list = [id_map.get(i, f"<unk_{i}>") for i in range(vocab_size)]
            vb = pack_str_list_blob(vocab_list)
            export_items.append(("tokenizer.vocab", DTYPE_U8, (len(vb),), vb))

            merges = tj.get("model", {}).get("merges", [])
            merges_norm = [" ".join(m) if isinstance(m, list) else str(m) for m in merges]
            mb = pack_str_list_blob(merges_norm)
            export_items.append(("tokenizer.merges", DTYPE_U8, (len(mb),), mb))

            special_obj = {item["content"]: int(item["id"]) for item in added_tokens}
            sb = json.dumps(special_obj, ensure_ascii=False).encode("utf-8")
            export_items.append(("tokenizer.special_tokens", DTYPE_U8, (len(sb),), sb))
            has_tok = 1

    flags = 0
    if has_qkv_bias:
        flags |= FLAG_HAS_QKV_BIAS
    if has_tok:
        flags |= FLAG_HAS_TOKENIZER_V2

    tensor_count = len(export_items)
    header_size = 64
    dir_size = tensor_count * 128
    cur_offset = align_up_64(header_size + dir_size)

    dir_entries = []
    manifest_tensors = []
    for name, dtype, shape, raw in export_items:
        name_b = name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))
        ndim = len(shape)
        s4 = [shape[i] if i < ndim else 0 for i in range(4)]
        nbytes = len(raw)
        crc = zlib.crc32(raw) & 0xFFFFFFFF

        entry = struct.pack(
            "<64sII4qQQII",
            name_padded,
            dtype,
            ndim,
            s4[0], s4[1], s4[2], s4[3],
            cur_offset,
            nbytes,
            crc,
            0,
        )
        assert len(entry) == 128
        dir_entries.append((entry, cur_offset, raw))
        manifest_tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": list(shape),
            "offset": cur_offset,
            "nbytes": nbytes,
            "crc32": crc,
        })
        cur_offset = align_up_64(cur_offset + nbytes)

    header = struct.pack(
        "<IIiiiiiiiffIIIII",
        MAGIC,
        VERSION_V2,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        vocab_size,
        max_seq_len,
        rms_norm_eps,
        rope_theta,
        0,
        tie_emb,
        has_tok,
        flags,
        tensor_count,
    )
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for entry, _, _ in dir_entries:
            f.write(entry)
        for _, off, raw in dir_entries:
            pos = f.tell()
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(raw)
        # Pad final file size to 64-byte boundary cleanly
        end_pad = align_up_64(f.tell()) - f.tell()
        if end_pad:
            f.write(b"\x00" * end_pad)

    total_bytes = out_path.stat().st_size
    if manifest_path is not None:
        manifest = {
            "version": VERSION_V2,
            "file_size": total_bytes,
            "tensor_count": tensor_count,
            "has_qkv_bias": has_qkv_bias,
            "tie_word_embeddings": bool(tie_emb),
            "tensors": manifest_tensors,
        }
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

    print(
        f"Exported v2 {hf_dir} -> {out_path} "
        f"({total_bytes / (1024 * 1024):.2f} MB, tensors={tensor_count}, qkv_bias={has_qkv_bias})"
    )


def main():
    parser = argparse.ArgumentParser(description="Export HF Llama/Qwen2 model to .minf v2")
    parser.add_argument("--hf-dir", required=True, type=Path, help="HuggingFace model directory")
    parser.add_argument("--out", required=True, type=Path, help="Output .minf file path")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest for checksum verification")
    args = parser.parse_args()
    export_hf_model(args.hf_dir, args.out, args.manifest)


if __name__ == "__main__":
    main()
