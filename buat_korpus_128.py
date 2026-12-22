"""Buat data/korpus_128.jsonl dari korpus induk 92 chunk (perlu tokenizer IndoBERT).

    python buat_korpus_128.py
"""
import json
import os

from transformers import AutoTokenizer

from ragexp.chunking import MAX_TOKENS, pecah_korpus
from ragexp.corpus import load_chunks
from ragexp.embed import INDOBERT

HERE = os.path.dirname(os.path.abspath(__file__))
INDUK = os.path.join(HERE, "data", "juknis_extracted_normalized.jsonl")
HASIL = os.path.join(HERE, "data", "korpus_128.jsonl")


def main():
    tok = AutoTokenizer.from_pretrained(INDOBERT)
    count = lambda t: len(tok(t)["input_ids"])
    induk = load_chunks(INDUK)
    potongan = pecah_korpus(induk, count)
    with open(HASIL, "w", encoding="utf-8") as f:
        for p in potongan:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    pkh = sum(p["chunk_id"].startswith("PKH") for p in potongan)
    print(f"{len(induk)} chunk induk -> {len(potongan)} potongan (PKH {pkh}, ASPD {len(potongan) - pkh}), "
          f"token maks {max(p['jumlah_token'] for p in potongan)} (batas {MAX_TOKENS})")


if __name__ == "__main__":
    main()
