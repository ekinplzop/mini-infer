#!/usr/bin/env python3
"""
Phase 3/9: Run a HuggingFace CausalLM (Qwen2 / Llama-3) in FP32 and dump:
  - embedding.npy
  - layer_00.npy .. layer_{N-1}.npy
  - final_norm.npy
  - logits.npy
  - meta.json (prompt_tokens, greedy_N_tokens, greedy_N_text)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_default_prompt(tokenizer) -> str:
    vocab = tokenizer.get_vocab()
    if "<|start_header_id|>" in vocab and "<|eot_id|>" in vocab:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a helpful assistant.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            "你好，请用一句话介绍什么是计算机。<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    return (
        "<|im_start|>user\n"
        "你好，请用一句话介绍什么是计算机。"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Dump HF FP32 golden layer outputs and greedy tokens")
    parser.add_argument("--hf-dir", default=str(root / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--out-dir", default=str(root / "tests" / "golden_hf"))
    parser.add_argument("--prompt", default="", help="Optional explicit prompt string (auto-template if empty)")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    model_dir = Path(args.hf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading HF model in FP32 from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=False,
    )
    model.eval()

    prompt_text = args.prompt if args.prompt else build_default_prompt(tokenizer)
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long)

    captured = {}

    def make_hook(name: str):
        def hook_fn(_module, _inp, out):
            if name not in captured:
                t = out[0] if isinstance(out, tuple) else out
                captured[name] = t.detach().squeeze(0).cpu().to(torch.float32).numpy()
        return hook_fn

    handles = []
    handles.append(model.model.embed_tokens.register_forward_hook(make_hook("embedding")))
    n_layers = len(model.model.layers)
    for l in range(n_layers):
        handles.append(model.model.layers[l].register_forward_hook(make_hook(f"layer_{l:02d}")))
    handles.append(model.model.norm.register_forward_hook(make_hook("final_norm")))

    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=True)
        for h in handles:
            h.remove()

        last_logits = outputs.logits[0, -1, :].detach().cpu().to(torch.float32).numpy()
        past = outputs.past_key_values

        greedy_tokens = []
        next_id = int(np.argmax(last_logits))
        greedy_tokens.append(next_id)

        for _ in range(max(0, args.max_new_tokens - 1)):
            step_in = torch.tensor([[next_id]], dtype=torch.long)
            step_out = model(input_ids=step_in, past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            step_logits = step_out.logits[0, -1, :].detach().cpu().to(torch.float32).numpy()
            next_id = int(np.argmax(step_logits))
            greedy_tokens.append(next_id)

    np.save(out_dir / "embedding.npy", captured["embedding"])
    for l in range(n_layers):
        key = f"layer_{l:02d}"
        np.save(out_dir / f"{key}.npy", captured[key])
    np.save(out_dir / "final_norm.npy", captured["final_norm"])
    np.save(out_dir / "logits.npy", last_logits)

    decoded_text = tokenizer.decode(greedy_tokens, skip_special_tokens=False)
    meta = {
        "model_dir": str(model_dir),
        "prompt_text": prompt_text,
        "prompt_tokens": [int(t) for t in prompt_tokens],
        "n_layers": n_layers,
        "dim": int(model.config.hidden_size),
        "vocab_size": int(model.config.vocab_size),
        "greedy_32_tokens": greedy_tokens,
        "greedy_32_text": decoded_text,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved HF golden references to {out_dir}")
    print(f"Prompt tokens ({len(prompt_tokens)}): {prompt_tokens}")
    print(f"HF {args.max_new_tokens} greedy tokens: {greedy_tokens}")
    print(f"HF decoded text: {decoded_text!r}")


if __name__ == "__main__":
    main()
