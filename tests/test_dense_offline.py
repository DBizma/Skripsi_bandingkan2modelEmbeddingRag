"""Uji alur dense tanpa internet: BERT kecil berbobot acak dan vocab dari korpus.
Hanya memeriksa alur (bentuk vektor, normalisasi, pencarian cosine), bukan kualitas retrieval."""
import os
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ragexp.corpus import load_chunks
from ragexp.dense import cosine_search
from ragexp.embed import TransformerEmbedder

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "korpus_128.jsonl")


def test_alur_dense(tmp_path):
    chunks = load_chunks(DATA)
    words = sorted({t for c in chunks for t in re.findall(r"\w+", c["teks"].lower())})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words), encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab_file=str(vocab))
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=len(words) + 5, hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
    emb = TransformerEmbedder(model=transformers.BertModel(cfg), tokenizer=tok, max_length=128)
    ids = [c["chunk_id"] for c in chunks]
    mat = emb.encode([c["teks"] for c in chunks])
    assert mat.shape == (271, 32)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1)
    top, skor = cosine_search(mat[0], ids, mat, 10)
    assert top[0] == ids[0] and len(top) == 10
    assert skor == sorted(skor, reverse=True)
