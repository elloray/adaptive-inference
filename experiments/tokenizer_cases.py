"""Independent ByteLevel BPE checks for an existing local tokenizer. No model downloads."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from tokenizers import Tokenizer


def examples():
    yield from [
        "",
        " ",
        " a  b \n \r\t",
        "Hello, world!",
        "We'll WE'RE I've he'd can't DON'T won't",
        "Qwen3-ASR-1.7B 输入 1024 token",
        "臺灣，五百二十？",
        "مرحباً بالعالم",
        "नमस्ते",
        "1️⃣ 13579.123",
        "İstanbul Straße Καλημέρα",
        "café cafe\u0301 나 나",
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nTest \n<|im_end|>\n",
        "👩‍💻🙂🚊👨‍👩‍👧‍👦",
        "😀a😀b🇨🇳CJK文字",
        "\r\n\n\n 啊？\n\t",
        "a" * 2049,
        "   ..!!--\n\n  ? / \t® ©",
        "标点、字节…🚀 １２３ 🏳️‍🌈",
        "\0\u200b\u00a0 ",
    ]
    rng = random.Random(1837)
    alphabet = list("0123aZ'!?。零🙂é¡‖\r\t\n ，.Ç|αΔ") + ["e\u0301", "👩‍💻", "<|im_end|>", "♧", "’s"]
    for _ in range(250):
        yield "".join(rng.choices(alphabet, k=rng.randrange(1, 150)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    vocab = Tokenizer.from_file(str(args.tokenizer))
    rows = []
    for text in examples():
        ids = vocab.encode(text, add_special_tokens=False).ids
        rows.append(
            {
                "text": text,
                "ids": ids,
                "decoded": vocab.decode(ids, skip_special_tokens=False),
                "omitted": vocab.decode(ids, skip_special_tokens=True),
            }
        )
    with args.output.open("x") as f:
        json.dump({"digest": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(), "cases": rows}, f)
    print("BPE examples", len(rows), "tokens", sum(len(r["ids"]) for r in rows))
