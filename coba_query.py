"""Coba satu query pada korpus 271 potongan (128 token) dan tampilkan 10 teratas tiap skenario.

    python coba_query.py "teks query"            # skenario B (IndoBERT)
    python coba_query.py "teks query" --openai   # tambah skenario A (butuh OPENAI_API_KEY)
"""
import os
import sys

from ragexp.corpus import load_chunks
from ragexp.dense import cosine_search
from ragexp.embed import OpenAIEmbedder, TransformerEmbedder

DATA = os.path.join(os.path.dirname(__file__), "data", "korpus_128.jsonl")


def tampil(nama, ids, skor):
    print(f"\n{nama}")
    for i, (d, s) in enumerate(zip(ids, skor), start=1):
        print(f"  {i:2d}. {d}  ({s:.4f})")


def main():
    query = sys.argv[1]
    chunks = load_chunks(DATA)
    ids, teks = [c["chunk_id"] for c in chunks], [c["teks"] for c in chunks]
    pemodel = [("B  IndoBERT (all-indobert-base-v4)", TransformerEmbedder())]
    if "--openai" in sys.argv:
        pemodel.insert(0, ("A  OpenAI (text-embedding-3-small)", OpenAIEmbedder()))
    for nama, emb in pemodel:
        mat = emb.encode(teks)
        tampil(nama, *cosine_search(emb.encode([query])[0], ids, mat, 10))


if __name__ == "__main__":
    main()
