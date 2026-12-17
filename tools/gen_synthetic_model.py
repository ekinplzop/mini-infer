#!/usr/bin/env python3
"""
Generates a deterministic synthetic Llama/Qwen2-style .minf model and
computes exact FP32 golden reference logits for end-to-end C++ verification.
Uses pure Python stdlib (no third-party dependencies required).
"""

import math
import os
import random
import struct
from pathlib import Path

MAGIC = 0x464E494D  # 'MINF'
VERSION = 1


def rmsnorm(x, w, eps):
    ss = sum(v * v for v in x) / len(x)
    inv_rms = 1.0 / math.sqrt(ss + eps)
    return [x[i] * inv_rms * w[i] for i in range(len(x))]


def matvec(mat, rows, cols, x):
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        acc = 0.0
        for c in range(cols):
            acc += mat[base + c] * x[c]
        out[r] = acc
    return out


def rope(q, k, n_heads, n_kv_heads, head_dim, pos, theta):
    half = head_dim // 2
    q = list(q)
    k = list(k)
    for i in range(half):
        freq = 1.0 / (theta ** (2.0 * i / head_dim))
        angle = pos * freq
        c = math.cos(angle)
        s = math.sin(angle)
        for h in range(n_heads):
            off = h * head_dim
            q0, q1 = q[off + i], q[off + i + half]
            q[off + i] = q0 * c - q1 * s
            q[off + i + half] = q0 * s + q1 * c
        for h in range(n_kv_heads):
            off = h * head_dim
            k0, k1 = k[off + i], k[off + i + half]
            k[off + i] = k0 * c - k1 * s
            k[off + i + half] = k0 * s + k1 * c
    return q, k


def softmax(vals):
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def swiglu(gate, up):
    out = [0.0] * len(gate)
    for i in range(len(gate)):
        g = gate[i]
        silu = g / (1.0 + math.exp(-g))
        out[i] = silu * up[i]
    return out


def forward_step(token, pos, cfg, weights, k_caches, v_caches):
    dim = cfg["dim"]
    hidden_dim = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    kv_mul = n_heads // n_kv_heads
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]

    emb = weights["token_embedding"]
    x = emb[token * dim : (token + 1) * dim]

    for l in range(n_layers):
        lw = weights["layers"][l]
        xb = rmsnorm(x, lw["attn_norm"], eps)
        q = matvec(lw["wq"], dim, dim, xb)
        k = matvec(lw["wk"], kv_dim, dim, xb)
        v = matvec(lw["wv"], kv_dim, dim, xb)
        q, k = rope(q, k, n_heads, n_kv_heads, head_dim, pos, theta)

        k_caches[l].append(k)
        v_caches[l].append(v)

        attn_out = [0.0] * dim
        scale = 1.0 / math.sqrt(head_dim)
        seq_len = len(k_caches[l])
        for h in range(n_heads):
            qh = q[h * head_dim : (h + 1) * head_dim]
            kv_h = h // kv_mul
            scores = []
            for t in range(seq_len):
                kh = k_caches[l][t][kv_h * head_dim : (kv_h + 1) * head_dim]
                dot = sum(qh[d] * kh[d] for d in range(head_dim))
                scores.append(dot * scale)
            probs = softmax(scores)
            for d in range(head_dim):
                acc = 0.0
                for t in range(seq_len):
                    acc += probs[t] * v_caches[l][t][kv_h * head_dim + d]
                attn_out[h * head_dim + d] = acc

        o_proj = matvec(lw["wo"], dim, dim, attn_out)
        x = [x[i] + o_proj[i] for i in range(dim)]

        xb = rmsnorm(x, lw["ffn_norm"], eps)
        gate = matvec(lw["w_gate"], hidden_dim, dim, xb)
        up = matvec(lw["w_up"], hidden_dim, dim, xb)
        act = swiglu(gate, up)
        down = matvec(lw["w_down"], dim, hidden_dim, act)
        x = [x[i] + down[i] for i in range(dim)]

    xb = rmsnorm(x, weights["final_norm"], eps)
    logits = matvec(weights["lm_head"], cfg["vocab_size"], dim, xb)
    return logits


def main():
    out_dir = Path(__file__).resolve().parent.parent / "tests" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "tiny_model.minf"
    golden_path = out_dir / "golden_logits.bin"

    cfg = {
        "dim": 128,
        "hidden_dim": 384,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 512,
        "max_seq_len": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }

    rng = random.Random(2026)

    def rand_vec(n, std=0.08):
        # Round to float32 exact values so Python and C++ see identical weights
        vals = [rng.gauss(0.0, std) for _ in range(n)]
        packed = struct.pack(f"<{n}f", *vals)
        return list(struct.unpack(f"<{n}f", packed))

    def ones_vec(n):
        return [1.0] * n

    dim = cfg["dim"]
    hidden_dim = cfg["hidden_dim"]
    kv_dim = cfg["n_kv_heads"] * (dim // cfg["n_heads"])
    vocab_size = cfg["vocab_size"]

    weights = {
        "token_embedding": rand_vec(vocab_size * dim, 0.1),
        "layers": [],
        "final_norm": ones_vec(dim),
        "lm_head": rand_vec(vocab_size * dim, 0.1),
    }

    for _ in range(cfg["n_layers"]):
        weights["layers"].append({
            "attn_norm": ones_vec(dim),
            "wq": rand_vec(dim * dim, 0.08),
            "wk": rand_vec(kv_dim * dim, 0.08),
            "wv": rand_vec(kv_dim * dim, 0.08),
            "wo": rand_vec(dim * dim, 0.08),
            "ffn_norm": ones_vec(dim),
            "w_gate": rand_vec(hidden_dim * dim, 0.08),
            "w_up": rand_vec(hidden_dim * dim, 0.08),
            "w_down": rand_vec(dim * hidden_dim, 0.08),
        })

    # Simple printable ASCII + token ID vocabulary
    vocab = []
    for i in range(vocab_size):
        if 32 <= i < 127:
            vocab.append(chr(i))
        else:
            vocab.append(f"<tok_{i}>")

    header = struct.pack(
        "<IIiiiiiiiffIIIII",
        MAGIC,
        VERSION,
        cfg["dim"],
        cfg["hidden_dim"],
        cfg["n_layers"],
        cfg["n_heads"],
        cfg["n_kv_heads"],
        cfg["vocab_size"],
        cfg["max_seq_len"],
        cfg["rms_norm_eps"],
        cfg["rope_theta"],
        0,  # quant_mode = FP32
        0,  # tie_word_embeddings = 0
        1,  # has_vocab = 1
        0,  # flags
        0,  # reserved
    )
    assert len(header) == 64

    with open(model_path, "wb") as f:
        f.write(header)
        for tok in vocab:
            b = tok.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        pad = (64 - (f.tell() % 64)) % 64
        if pad:
            f.write(b"\x00" * pad)

        def write_floats(arr):
            f.write(struct.pack(f"<{len(arr)}f", *arr))

        write_floats(weights["token_embedding"])
        for lw in weights["layers"]:
            write_floats(lw["attn_norm"])
            write_floats(lw["wq"])
            write_floats(lw["wk"])
            write_floats(lw["wv"])
            write_floats(lw["wo"])
            write_floats(lw["ffn_norm"])
            write_floats(lw["w_gate"])
            write_floats(lw["w_up"])
            write_floats(lw["w_down"])
        write_floats(weights["final_norm"])
        write_floats(weights["lm_head"])

    # Compute golden reference logits for 4 prompt tokens + 4 greedy decode steps
    prompt_tokens = [72, 101, 108, 111]  # "Helo"
    k_caches = [[] for _ in range(cfg["n_layers"])]
    v_caches = [[] for _ in range(cfg["n_layers"])]

    logits = None
    for pos, tok in enumerate(prompt_tokens):
        logits = forward_step(tok, pos, cfg, weights, k_caches, v_caches)

    steps_logits = [logits]
    pred_tokens = []
    next_tok = max(range(vocab_size), key=lambda i: logits[i])
    pred_tokens.append(next_tok)

    for step in range(4):
        pos = len(prompt_tokens) + step
        logits = forward_step(next_tok, pos, cfg, weights, k_caches, v_caches)
        steps_logits.append(logits)
        next_tok = max(range(vocab_size), key=lambda i: logits[i])
        pred_tokens.append(next_tok)

    with open(golden_path, "wb") as f:
        f.write(struct.pack("<III", len(prompt_tokens), len(steps_logits), vocab_size))
        f.write(struct.pack(f"<{len(prompt_tokens)}i", *prompt_tokens))
        f.write(struct.pack(f"<{len(pred_tokens)}i", *pred_tokens))
        for sl in steps_logits:
            f.write(struct.pack(f"<{vocab_size}f", *sl))

    print(f"Generated {model_path} ({os.path.getsize(model_path)} bytes)")
    print(f"Generated {golden_path} ({os.path.getsize(golden_path)} bytes)")
    print(f"Prompt tokens: {prompt_tokens} -> Golden greedy tokens: {pred_tokens}")


if __name__ == "__main__":
    main()
