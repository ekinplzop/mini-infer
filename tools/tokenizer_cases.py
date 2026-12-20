#!/usr/bin/env python3
"""
Phase 4 Gate: Generate >= 1,200 challenging tokenizer edge cases and verify
100.0% exact parity between C++ mini_infer_cli (--tokenize-batch) and
HuggingFace AutoTokenizer(Qwen2.5-0.5B-Instruct, add_special_tokens=False).

Usage:
  python tools/tokenizer_cases.py --check
"""

import argparse
import random
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer


def find_cli_exe(root: Path) -> Path:
    candidates = [
        root / "build" / "audit" / "mini_infer_cli.exe",
        root / "build" / "mini_infer_cli.exe",
        root / "build" / "audit" / "mini_infer_cli",
        root / "build" / "mini_infer_cli",
    ]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        raise FileNotFoundError(f"Could not find mini_infer_cli binary in {candidates}")
    return max(existing, key=lambda p: p.stat().st_mtime)


def generate_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []

    def add(cat: str, text: str):
        cases.append((cat, text))

    # 1. Whitespace, indentation, CRLF, leading/trailing spaces
    ws_samples = [
        "", " ", "  ", "   ", "    ", "\t", "\t\t", "\n", "\r", "\r\n", "\n\n\r\n",
        "   hello", "  hello  ", "hello   ", "   \nhello", "hello\n   ",
        "   \r\n   \t\t  abc   ", "a   b    c     d", " ?hello !world  ...  ---",
        "foo\u00a0bar\u3000baz\u2003qux", "   \u00a0   !", "   !", " !", "  !!",
        "    \n    \n    def f():\n        pass\r\n",
    ]
    for s in ws_samples:
        add("whitespace", s)

    # 2. Case-insensitive English contractions & apostrophes
    contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
                    "'S", "'T", "'RE", "'VE", "'M", "'LL", "'D",
                    "'Re", "'Ve", "'Ll", "'rE", "'vE", "'lL"]
    stems = ["don", "I", "you", "we", "they", "he", "she", "it", "what", "who", "there", "can", "let"]
    for st in stems:
        for ct in contractions:
            add("contraction", st + ct)
            add("contraction", f" {st}{ct}  {st.upper()}{ct.swapcase()}!")
    add("contraction", "'student 'test 'react 'very 'mine 'llama 'dog 'llx 're0 '123 ' ")
    add("contraction", "don’t won’t I’m it’s")

    # 3. Numbers & Unicode \p{N}
    num_samples = [
        "0", "1", "2026", "20261217", "3.1415926535", "-0.001e+5", "0xDEADBEEF",
        "100,000.50", "1+2=3", "v2.5-0.5B", "①②③④⑤", "Ⅳ Ⅷ Ⅻ", "²³⁴ ½ ⅓ ¾",
        "٠١٢٣٤٥٦٧٨٩", "一二三四五", "2026年12月17日 23:45:09", "123abc456def",
    ]
    for s in num_samples:
        add("numbers", s)
    for n in range(1, 80):
        add("numbers_gen", f"val_{n}={n * 17}.{n % 99} ({n})")

    # 4. Multi-line C++ / Python / Shell code with spaces & tabs
    code_samples = [
        "#include <iostream>\nint main() {\n    int sum = 0;\n    for (int i = 1; i <= 100; ++i) {\n        sum += i;\n    }\n    return 0;\n}\n",
        "def quicksort(arr):\r\n    if len(arr) <= 1:\r\n        return arr\r\n    pivot = arr[len(arr) // 2]\r\n    return [x for x in arr if x < pivot]\r\n",
        "\tfor i in range(10):\n\t\tif i % 2 == 0:\n\t\t\tprint(f'even: {i}')\n",
        "const fn = (a, b = 42) => {\n  const msg = `hello ${a}`;\n  return msg.trim();\n};\n",
        "SELECT u.id, COUNT(*) AS cnt FROM users u WHERE u.age >= 18 GROUP BY u.id;\n",
        "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\n",
        "    // 4 spaces\n        // 8 spaces\n            // 12 spaces\n                // 16 spaces\n",
    ]
    for s in code_samples:
        add("code", s)

    # 5. Chinese, English mixed, CJK punctuation, Japanese, Korean
    cjk_samples = [
        "你好，世界！",
        "Mini-Infer：纯 C++20 从零实现的大模型推理引擎。",
        "中英混排测试：PagedAttention 显存利用率提升 83.81%，支持 INT8 Q8_0 量化与 AVX2+FMA。",
        "「你好」、『世界』、【重点】、（括号）、——破折号……省略号！",
        "日本語のテスト：東京スカイツリーは634メートルです。",
        "한국어 테스트: 안녕하세요, 반갑습니다!",
        "Привет мир! Γειά σου Κόσμε! مرحبا بالعالم",
    ]
    for s in cjk_samples:
        add("cjk", s)

    # 6. 4-byte Emojis, ZWJ sequences, skin tones, flags
    emoji_samples = [
        "👋", "🌍", "🚀🔥💯✨", "Hello 👋🌍 世界!",
        "👨‍👩‍👧‍👦", "👩‍💻🧑‍🚀👨‍🔬", "👍🏻👍🏽👍🏿", "🇨🇳🇺🇸🇯🇵🇬🇧",
        "😀😃😄😁😆😅😂🤣😊😇", "❤️🧡💛💚💙💜🖤🤍🤎💔",
        "emoji+text: 🎉恭喜通过Phase4🎉 测试完成🚀",
    ]
    for s in emoji_samples:
        add("emoji", s)

    # 7. Unicode NFC normalization (NFD inputs -> must normalize to NFC before split)
    nfc_samples = [
        "e\u0301", "E\u0301", "a\u0300\u0323", "a\u0323\u0300",
        "o\u0302\u0301", "u\u0308\u0304", "n\u0303", "c\u0327",
        "cafe\u0301 re\u0301sume\u0301 nai\u0308ve",
        "Tie\u0302\u0301ng Vie\u0323\u0302t",
        "\u03b1\u0301 \u03c9\u0313\u0300 \u0438\u0306 \u0415\u0308",
        "\u1100\u1161\u11a8 \u1112\u1161\u11ab",  # Hangul NFD Jamo -> 각 한
        "\u212b \u2126 \u00c5",                  # Singleton decompositions (Angstrom -> A-ring, Ohm -> Omega)
    ]
    for s in nfc_samples:
        add("nfc", s)

    # 8. Special / Added tokens & ChatML prompts
    specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
        "<|image_pad|>", "<|video_pad|>",
        "<tool_call>", "</tool_call>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
    ]
    for sp in specials:
        add("special", sp)
        add("special", f"prefix {sp} suffix")
        add("special", f"{sp}{sp}")
        add("special", f"e\u0301{sp}a\u0300")  # Special token must NOT normalize across boundary
    add("special", "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\n你好👋<|im_end|>\n<|im_start|>assistant\n")
    add("special", "<|im_start|><|im_start|user|> <|im_end")  # Partial lookalikes

    # 9. Pseudo-random adversarial stress generator to exceed 1,200 total distinct cases
    rng = random.Random(20261217)
    pool = [
        "hello", "World", "  ", "   ", "\t", "\n", "\r\n", "'s", "'RE", "'ll", "'D",
        "123", "0", "9", "3.14", "你好", "测试", "，", "。", "！", "👋", "🚀", "👨‍👩‍👧‍👦",
        "def ", "return ", "    ", "++i;", "&&", "||", "::", "->",
        "e\u0301", "a\u0300\u0323", "\u00a0", "<|im_start|>", "<|im_end|>", "<tool_call>",
        "!", "?", "...", "---", "_", "/", "\\", "\"", "'", "(", ")", "[", "]", "{", "}",
    ]
    while len(cases) < 1250:
        k = rng.randint(1, 14)
        s = "".join(rng.choice(pool) for _ in range(k))
        add("adversarial", s)

    return cases


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Verify C++ BPE tokenizer parity against HuggingFace")
    parser.add_argument("--check", action="store_true", help="Run full C++ vs HF parity verification")
    parser.add_argument("--hf-dir", default=str(root / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--model", default=str(root / "models" / "qwen2.5-0.5b-instruct-fp32.minf"))
    args = parser.parse_args()

    model_dir = Path(args.hf_dir)
    minf_path = Path(args.model)

    cases = generate_cases()
    tok = None
    if args.check:
        if not model_dir.exists() or not minf_path.exists():
            print("[FAIL] Missing model files for tokenizer parity check.")
            return 1
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        vocab = tok.get_vocab()
        if "<|start_header_id|>" in vocab and "<|eot_id|>" in vocab:
            llama3_specials = [
                "<|begin_of_text|>", "<|end_of_text|>",
                "<|start_header_id|>", "<|end_header_id|>",
                "<|eot_id|>", "<|eom_id|>", "<|python_tag|>",
            ]
            for sp in llama3_specials:
                if sp in vocab:
                    cases.append(("llama3_special", sp))
                    cases.append(("llama3_special", f"prefix {sp} suffix"))
                    cases.append(("llama3_special", f"e\u0301{sp}2026"))
            cases.append((
                "llama3_chat",
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                "Count 123456789 and say hi👋!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ))
            for d in ("1", "12", "123", "1234", "12345", "123456", "1234567", "20261221", "9876543210"):
                cases.append(("llama3_digits", d))
                cases.append(("llama3_digits", f"ID:{d} v{d}.0"))

    print(f"Generated {len(cases)} tokenizer test cases.")

    if not args.check:
        return 0

    cli_exe = find_cli_exe(root)

    tmp_dir = root / "build"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_bin = tmp_dir / "tok_cases_in.bin"
    out_bin = tmp_dir / "tok_cases_out.bin"

    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", len(cases)))
        for _, text in cases:
            b = text.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            if b:
                f.write(b)

    cmd = [str(cli_exe), "--model", str(minf_path), "--tokenize-batch", str(in_bin), str(out_bin)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        print(f"[FAIL] CLI exited with {proc.returncode}")
        return 1

    encode_mismatches = 0
    decode_mismatches = 0
    stream_mismatches = 0
    shown = 0

    with open(out_bin, "rb") as f:
        (n_out,) = struct.unpack("<I", f.read(4))
        assert n_out == len(cases), f"Count mismatch: {n_out} vs {len(cases)}"

        for idx, (cat, text) in enumerate(cases):
            (n_ids,) = struct.unpack("<I", f.read(4))
            cpp_ids = list(struct.unpack(f"<{n_ids}i", f.read(4 * n_ids))) if n_ids else []
            (dec_len,) = struct.unpack("<I", f.read(4))
            cpp_dec = f.read(dec_len).decode("utf-8", errors="replace") if dec_len else ""
            (str_len,) = struct.unpack("<I", f.read(4))
            cpp_stream = f.read(str_len).decode("utf-8", errors="replace") if str_len else ""

            hf_ids = tok.encode(text, add_special_tokens=False)
            hf_dec = tok.decode(hf_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

            enc_ok = (cpp_ids == hf_ids)
            dec_ok = (cpp_dec == hf_dec)
            str_ok = (cpp_stream == hf_dec)

            if not enc_ok:
                encode_mismatches += 1
            if not dec_ok:
                decode_mismatches += 1
            if not str_ok:
                stream_mismatches += 1

            if (not enc_ok or not dec_ok or not str_ok) and shown < 15:
                shown += 1
                print(f"[MISMATCH #{idx} ({cat})] text={text!r}")
                if not enc_ok:
                    print(f"  HF  ids: {hf_ids}")
                    print(f"  C++ ids: {cpp_ids}")
                if not dec_ok:
                    print(f"  HF  dec: {hf_dec!r}")
                    print(f"  C++ dec: {cpp_dec!r}")
                if not str_ok:
                    print(f"  C++ str: {cpp_stream!r}")

    total = len(cases)
    print(f"Encode parity    : {total - encode_mismatches}/{total} exact match")
    print(f"Decode parity    : {total - decode_mismatches}/{total} exact match")
    print(f"Streaming parity : {total - stream_mismatches}/{total} exact match")

    if encode_mismatches == 0 and decode_mismatches == 0 and stream_mismatches == 0:
        print("[PASS] Phase 4 Tokenizer Gate: 100.0% parity across all cases!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
