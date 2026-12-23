#!/usr/bin/env python3
"""
Export a HuggingFace Llama / Qwen2 / Llama-3 safetensors model directory to mini-infer .minf v2 format.
Uses streaming tensor-by-tensor reads/writes to keep peak RAM < 1 GB even on 1.5B+ models.

Supports:
  - FP32 or offline Q8_0 quantized weights (with FP32 norms, QKV biases & RoPE scaling params)
  - Explicit 128-byte tensor directory, 64-byte aligned payloads, IEEE CRC32 checksums
  - Tokenizer vocab / merges / special_tokens blobs
  - Llama-3 piecewise frequency RoPE scaling (`kMinfFlagLlama3Rope = 1 << 2`)
  - Llama-3 tiktoken BPE profile (`kMinfFlagLlama3Tokenizer = 1 << 3`)

Usage:
  python tools/export_hf.py --hf-dir models/Qwen2.5-1.5B-Instruct --out models/qwen2.5-1.5b-instruct-q8_0.minf --quant q8_0
  python tools/export_hf.py --hf-dir models/Llama-3.2-1B-Instruct --out models/llama-3.2-1b-instruct-q8_0.minf --quant q8_0
"""

import argparse
import gc
import json
import struct
import zlib
from pathlib import Path

MAGIC = 0x464E494D  # 'MINF'
VERSION_V2 = 2
FLAG_HAS_QKV_BIAS = 1 << 0
FLAG_HAS_TOKENIZER_V2 = 1 << 1
FLAG_LLAMA3_ROPE = 1 << 2
FLAG_LLAMA3_TOKENIZER = 1 << 3

DTYPE_FP32 = 0
DTYPE_Q8_0 = 3
DTYPE_U8 = 4
DTYPE_Q4_0 = 5

QUANT_NONE_FP32 = 0
QUANT_Q8_0 = 1
QUANT_Q4_0 = 2


def align_up_64(n: int) -> int:
    return (n + 63) & ~63


def pack_str_list_blob(items: list[str]) -> bytes:
    parts = [struct.pack("<I", len(items))]
    for s in items:
        b = s.encode("utf-8", errors="replace")
        parts.append(struct.pack("<I", len(b)))
        parts.append(b)
    return b"".join(parts)


def detect_llama3_tokenizer(tj: dict) -> bool:
    if tj.get("normalizer") is not None:
        return False

    def contains_llama3_regex(node) -> bool:
        if isinstance(node, dict):
            pat = node.get("pattern")
            if isinstance(pat, dict) and "\\p{N}{1,3}" in str(pat.get("Regex", "")):
                return True
            for v in node.values():
                if contains_llama3_regex(v):
                    return True
        elif isinstance(node, list):
            for item in node:
                if contains_llama3_regex(item):
                    return True
        return False

    return contains_llama3_regex(tj.get("pre_tokenizer"))


def quantize_matrix_q8_0(arr, np) -> bytes:
    assert arr.ndim == 2
    out_dim, in_dim = arr.shape
    padded_in = ((in_dim + 31) // 32) * 32
    groups = padded_in // 32
    if padded_in != in_dim:
        arr_pad = np.zeros((out_dim, padded_in), dtype=np.float32)
        arr_pad[:, :in_dim] = arr
    else:
        arr_pad = np.ascontiguousarray(arr, dtype=np.float32)

    reshaped = arr_pad.reshape(out_dim, groups, 32)
    max_abs = np.max(np.abs(reshaped), axis=2)
    scales = (max_abs / 127.0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_scales = np.where(max_abs > 0.0, 127.0 / max_abs, 0.0).astype(np.float32)
    qs = np.clip(np.rint(reshaped * inv_scales[:, :, None]), -127, 127).astype(np.int8).reshape(out_dim, padded_in)

    qs_bytes = np.ascontiguousarray(qs).tobytes()
    scales_bytes = np.ascontiguousarray(scales).tobytes()
    pad_len = align_up_64(len(qs_bytes)) - len(qs_bytes)
    return qs_bytes + (b"\x00" * pad_len) + scales_bytes


def quantize_matrix_q4_0(arr, np) -> bytes:
    """Group-wise Q4_0 (group_size=32, 18 bytes/group = 7.11x reduction vs FP32).
    Split-half nibble packing: byte[j] = q[j] | (q[j+16] << 4), q in [0, 15], FP16 scale.
    """
    assert arr.ndim == 2
    out_dim, in_dim = arr.shape
    padded_in = ((in_dim + 31) // 32) * 32
    groups = padded_in // 32
    if padded_in != in_dim:
        arr_pad = np.zeros((out_dim, padded_in), dtype=np.float32)
        arr_pad[:, :in_dim] = arr
    else:
        arr_pad = np.ascontiguousarray(arr, dtype=np.float32)

    reshaped = arr_pad.reshape(out_dim, groups, 32)
    max_val = np.max(reshaped, axis=2)
    min_val = np.min(reshaped, axis=2)
    scale_f32 = np.maximum(np.maximum(max_val / 7.0, -min_val / 8.0), 0.0).astype(np.float32)
    scales_f16 = scale_f32.astype(np.float16)
    d = scales_f16.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(d > 0.0, 1.0 / d, 0.0).astype(np.float32)

    q = np.clip(np.rint(reshaped * inv_d[:, :, None]) + 8.0, 0, 15).astype(np.uint8)
    packed = (q[:, :, :16] | (q[:, :, 16:] << 4)).reshape(out_dim, groups * 16)

    qs_bytes = np.ascontiguousarray(packed).tobytes()
    scales_bytes = np.ascontiguousarray(scales_f16).tobytes()
    pad_len = align_up_64(len(qs_bytes)) - len(qs_bytes)
    return qs_bytes + (b"\x00" * pad_len) + scales_bytes


def export_hf_model(
    hf_dir: Path,
    out_path: Path,
    quant: str = "fp32",
    manifest_path: Path | None = None,
    max_seq_len_override: int = 0,
    q4_embed: str = "q8_0",
):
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
    cfg_max_pos = int(cfg.get("max_position_embeddings", 2048))
    if max_seq_len_override > 0:
        max_seq_len = min(cfg_max_pos, max_seq_len_override)
    else:
        max_seq_len = min(cfg_max_pos, 32768)
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    tie_emb = 1 if cfg.get("tie_word_embeddings", False) else 0

    rope_scaling = cfg.get("rope_scaling") or {}
    has_llama3_rope = (
        isinstance(rope_scaling, dict)
        and (rope_scaling.get("rope_type") == "llama3" or rope_scaling.get("type") == "llama3")
    )

    shards = sorted(hf_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {hf_dir}")

    # Pass 1: Index tensor -> (shard_path, shape) without reading tensor payloads into RAM
    tensor_index: dict[str, tuple[Path, tuple[int, ...]]] = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                shape = tuple(int(d) for d in sf.get_slice(key).get_shape())
                tensor_index[key] = (shard, shape)

    use_q8 = (quant == "q8_0")
    use_q4 = (quant == "q4_0")
    # Plan ordered export specs: ("tensor", name, is_weight) | ("bytes", name, dtype, shape, raw)
    plan: list[tuple] = []
    has_qkv_bias = False

    def plan_tensor(name: str, is_weight: bool):
        plan.append(("tensor", name, is_weight))

    plan_tensor("model.embed_tokens.weight", True)
    for l in range(n_layers):
        p = f"model.layers.{l}"
        plan_tensor(f"{p}.input_layernorm.weight", False)
        plan_tensor(f"{p}.self_attn.q_proj.weight", True)
        plan_tensor(f"{p}.self_attn.k_proj.weight", True)
        plan_tensor(f"{p}.self_attn.v_proj.weight", True)
        for bname in (
            f"{p}.self_attn.q_proj.bias",
            f"{p}.self_attn.k_proj.bias",
            f"{p}.self_attn.v_proj.bias",
        ):
            if bname in tensor_index:
                has_qkv_bias = True
                plan_tensor(bname, False)
        plan_tensor(f"{p}.self_attn.o_proj.weight", True)
        plan_tensor(f"{p}.post_attention_layernorm.weight", False)
        plan_tensor(f"{p}.mlp.gate_proj.weight", True)
        plan_tensor(f"{p}.mlp.up_proj.weight", True)
        plan_tensor(f"{p}.mlp.down_proj.weight", True)
    plan_tensor("model.norm.weight", False)
    if not tie_emb and "lm_head.weight" in tensor_index:
        plan_tensor("lm_head.weight", True)

    if has_llama3_rope:
        rs_vals = (
            float(rope_scaling["factor"]),
            float(rope_scaling["low_freq_factor"]),
            float(rope_scaling["high_freq_factor"]),
            float(rope_scaling["original_max_position_embeddings"]),
        )
        rs_raw = struct.pack("<4f", *rs_vals)
        plan.append(("bytes", "model.rope_scaling", DTYPE_FP32, (4,), rs_raw))

    has_tok = 0
    has_llama3_tok = False
    tok_json = hf_dir / "tokenizer.json"
    if tok_json.exists():
        with open(tok_json, "r", encoding="utf-8") as f:
            tj = json.load(f)
        has_llama3_tok = detect_llama3_tokenizer(tj)
        raw_vocab = tj.get("model", {}).get("vocab", {})
        added_tokens = tj.get("added_tokens", [])
        if raw_vocab:
            id_map = {int(v): k for k, v in raw_vocab.items()}
            for item in added_tokens:
                tid = int(item["id"])
                id_map[tid] = item["content"]
            vocab_list = [id_map.get(i, f"<unk_{i}>") for i in range(vocab_size)]
            vb = pack_str_list_blob(vocab_list)
            plan.append(("bytes", "tokenizer.vocab", DTYPE_U8, (len(vb),), vb))

            merges = tj.get("model", {}).get("merges", [])
            merges_norm = [" ".join(m) if isinstance(m, list) else str(m) for m in merges]
            mb = pack_str_list_blob(merges_norm)
            plan.append(("bytes", "tokenizer.merges", DTYPE_U8, (len(mb),), mb))

            special_obj = {item["content"]: int(item["id"]) for item in added_tokens}
            sb = json.dumps(special_obj, ensure_ascii=False).encode("utf-8")
            plan.append(("bytes", "tokenizer.special_tokens", DTYPE_U8, (len(sb),), sb))
            has_tok = 1

    flags = 0
    if has_qkv_bias:
        flags |= FLAG_HAS_QKV_BIAS
    if has_tok:
        flags |= FLAG_HAS_TOKENIZER_V2
    if has_llama3_rope:
        flags |= FLAG_LLAMA3_ROPE
    if has_llama3_tok:
        flags |= FLAG_LLAMA3_TOKENIZER

    tensor_count = len(plan)
    header_size = 64
    dir_size = tensor_count * 128
    payload_start = align_up_64(header_size + dir_size)

    # Pass 2: Stream one tensor at a time directly to output file, keeping RAM bounded
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dir_entries: list[bytes] = []
    manifest_tensors: list[dict] = []
    cur_offset = payload_start

    # Cache open safetensors handles (lazy open/close per shard to minimize file descriptors)
    open_handles: dict[Path, object] = {}
    ctx_managers: list[object] = []

    def load_tensor_fp32(name: str):
        shard_path, _ = tensor_index[name]
        if shard_path not in open_handles:
            cm = safe_open(shard_path, framework="pt", device="cpu")
            handle = cm.__enter__()
            ctx_managers.append(cm)
            open_handles[shard_path] = handle
        t = open_handles[shard_path].get_tensor(name).to(torch.float32).contiguous()
        return t, t.numpy()

    try:
        with open(out_path, "wb") as f:
            f.write(b"\x00" * payload_start)

            for idx, item in enumerate(plan):
                if item[0] == "tensor":
                    _, name, is_weight = item
                    t_keep, arr = load_tensor_fp32(name)
                    shape = tuple(int(d) for d in arr.shape)
                    if is_weight and use_q4:
                        is_embed_or_head = name in ("model.embed_tokens.weight", "lm_head.weight")
                        if is_embed_or_head and q4_embed == "q8_0":
                            dtype = DTYPE_Q8_0
                            raw = quantize_matrix_q8_0(arr, np)
                        else:
                            dtype = DTYPE_Q4_0
                            raw = quantize_matrix_q4_0(arr, np)
                    elif is_weight and use_q8:
                        dtype = DTYPE_Q8_0
                        raw = quantize_matrix_q8_0(arr, np)
                    else:
                        dtype = DTYPE_FP32
                        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                    del arr, t_keep
                else:
                    _, name, dtype, shape, raw = item

                name_b = name.encode("utf-8")
                if len(name_b) >= 64:
                    raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
                name_padded = name_b + b"\x00" * (64 - len(name_b))
                ndim = len(shape)
                s4 = [shape[i] if i < ndim else 0 for i in range(4)]
                nbytes = len(raw)
                crc = zlib.crc32(raw) & 0xFFFFFFFF

                pos = f.tell()
                if cur_offset > pos:
                    f.write(b"\x00" * (cur_offset - pos))
                f.write(raw)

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
                dir_entries.append(entry)
                manifest_tensors.append({
                    "name": name,
                    "dtype": dtype,
                    "shape": list(shape),
                    "offset": cur_offset,
                    "nbytes": nbytes,
                    "crc32": crc,
                })
                cur_offset = align_up_64(cur_offset + nbytes)
                del raw

            end_pad = align_up_64(f.tell()) - f.tell()
            if end_pad:
                f.write(b"\x00" * end_pad)

            quant_mode = QUANT_Q4_0 if use_q4 else (QUANT_Q8_0 if use_q8 else QUANT_NONE_FP32)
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
                quant_mode,
                tie_emb,
                has_tok,
                flags,
                tensor_count,
            )
            assert len(header) == 64

            f.seek(0)
            f.write(header)
            for entry in dir_entries:
                f.write(entry)
    finally:
        for cm in reversed(ctx_managers):
            cm.__exit__(None, None, None)
        gc.collect()

    total_bytes = out_path.stat().st_size
    if manifest_path is not None:
        manifest = {
            "version": VERSION_V2,
            "quant": quant,
            "file_size": total_bytes,
            "tensor_count": tensor_count,
            "max_seq_len": max_seq_len,
            "has_qkv_bias": has_qkv_bias,
            "has_llama3_rope": has_llama3_rope,
            "has_llama3_tokenizer": has_llama3_tok,
            "tie_word_embeddings": bool(tie_emb),
            "tensors": manifest_tensors,
        }
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

    print(
        f"Exported v2 ({quant}) {hf_dir} -> {out_path} "
        f"({total_bytes / (1024 * 1024):.2f} MB, tensors={tensor_count}, "
        f"max_seq={max_seq_len}, qkv_bias={has_qkv_bias}, "
        f"llama3_rope={has_llama3_rope}, llama3_tok={has_llama3_tok})"
    )


def main():
    parser = argparse.ArgumentParser(description="Export HF Llama/Qwen2/Llama-3 model to .minf v2 (streaming)")
    parser.add_argument("--hf-dir", required=True, type=Path, help="HuggingFace model directory")
    parser.add_argument("--out", required=True, type=Path, help="Output .minf file path")
    parser.add_argument("--quant", choices=["fp32", "q8_0", "q4_0"], default="fp32", help="Weight quantization mode")
    parser.add_argument("--q4-embed", choices=["q8_0", "q4_0"], default="q8_0", help="Embedding/lm_head dtype when --quant q4_0")
    parser.add_argument("--max-seq-len", type=int, default=0, help="Override runtime max_seq_len (0=min(cfg, 32768))")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest for checksum verification")
    args = parser.parse_args()
    export_hf_model(args.hf_dir, args.out, args.quant, args.manifest, args.max_seq_len, args.q4_embed)


if __name__ == "__main__":
    main()
