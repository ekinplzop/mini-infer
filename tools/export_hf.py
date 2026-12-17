#!/usr/bin/env python3
"""
Export a HuggingFace Llama / Qwen2 safetensors model directory to mini-infer .minf format.

Usage:
  python tools/export_hf.py --hf-dir /path/to/Qwen2.5-0.5B --out model.minf
"""

import argparse
import json
import struct
from pathlib import Path

MAGIC = 0x464E494D  # 'MINF'
VERSION = 1


def export_hf_model(hf_dir: Path, out_path: Path):
    try:
        import numpy as np
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "export_hf.py requires 'numpy' and 'safetensors'. "
            "Install via: pip install numpy safetensors"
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
        with safe_open(shard, framework="np", device="cpu") as sf:
            for key in sf.keys():
                tensors[key] = sf.get_tensor(key).astype(np.float32)

    # Optional tokenizer vocab extraction
    vocab = []
    tok_json = hf_dir / "tokenizer.json"
    if tok_json.exists():
        with open(tok_json, "r", encoding="utf-8") as f:
            tj = json.load(f)
        raw_vocab = tj.get("model", {}).get("vocab", {})
        if raw_vocab:
            id_map = {int(v): k for k, v in raw_vocab.items()}
            vocab = [id_map.get(i, f"<unk_{i}>") for i in range(vocab_size)]

    has_vocab = 1 if len(vocab) == vocab_size else 0
    header = struct.pack(
        "<IIiiiiiiiffIIIII",
        MAGIC,
        VERSION,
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
        has_vocab,
        0,
        0,
    )

    with open(out_path, "wb") as f:
        f.write(header)
        if has_vocab:
            for tok in vocab:
                b = tok.encode("utf-8", errors="replace")
                f.write(struct.pack("<I", len(b)))
                f.write(b)
            pad = (64 - (f.tell() % 64)) % 64
            if pad:
                f.write(b"\x00" * pad)

        def write_tensor(name: str):
            arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
            f.write(arr.tobytes())

        write_tensor("model.embed_tokens.weight")
        for l in range(n_layers):
            p = f"model.layers.{l}"
            write_tensor(f"{p}.input_layernorm.weight")
            write_tensor(f"{p}.self_attn.q_proj.weight")
            write_tensor(f"{p}.self_attn.k_proj.weight")
            write_tensor(f"{p}.self_attn.v_proj.weight")
            write_tensor(f"{p}.self_attn.o_proj.weight")
            write_tensor(f"{p}.post_attention_layernorm.weight")
            write_tensor(f"{p}.mlp.gate_proj.weight")
            write_tensor(f"{p}.mlp.up_proj.weight")
            write_tensor(f"{p}.mlp.down_proj.weight")
        write_tensor("model.norm.weight")
        if not tie_emb:
            write_tensor("lm_head.weight")

    print(f"Exported {hf_dir} -> {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Export HF Llama/Qwen2 model to .minf")
    parser.add_argument("--hf-dir", required=True, type=Path, help="HuggingFace model directory")
    parser.add_argument("--out", required=True, type=Path, help="Output .minf file path")
    args = parser.parse_args()
    export_hf_model(args.hf_dir, args.out)


if __name__ == "__main__":
    main()
