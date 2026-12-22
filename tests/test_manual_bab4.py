"""Mencocokkan kode dengan angka perhitungan manual Subbab 4.4 (mean pooling, cosine, metrik, Wilcoxon, kappa)."""
import os

import numpy as np
import pytest

from ragexp.corpus import load_chunks
from ragexp.dense import cosine, mean_pooling
from ragexp.metrics import evaluate_query, mean, reciprocal_rank
from ragexp.stats import cohen_kappa


def test_mean_pooling():
    h = [[0.30, 0.90, 0.00, 0.10], [0.50, 0.60, 0.20, 0.30], [0.40, 0.60, 0.10, 0.20], [0.90, 0.10, 0.80, 0.70]]
    v = mean_pooling(h, [1, 1, 1, 0])
    assert np.allclose(v, [0.40, 0.70, 0.10, 0.20])


def test_cosine_dan_peringkat():
    q = [0.40, 0.70, 0.10, 0.20]
    vecs = {"d1": [0.50, 0.60, 0.20, 0.10], "d2": [0.30, 0.40, 0.70, 0.10], "d3": [0.20, 0.30, 0.10, 0.80],
            "d4": [0.60, 0.30, 0.50, 0.20], "d5": [0.10, 0.20, 0.30, 0.60]}
    cos = {d: cosine(q, v) for d, v in vecs.items()}
    assert cos["d1"] == pytest.approx(0.9710, abs=1e-4)
    assert sorted(cos, key=lambda d: -cos[d]) == ["d1", "d4", "d2", "d3", "d5"]
    # model A (vektor ilustratif Tabel 4.4 kolom model A)
    qa = [0.30, 0.50, 0.40, 0.20]
    vecs_a = {"d1": [0.20, 0.60, 0.20, 0.30], "d2": [0.40, 0.40, 0.60, 0.20], "d3": [0.10, 0.30, 0.20, 0.80],
              "d4": [0.50, 0.20, 0.60, 0.30], "d5": [0.20, 0.10, 0.40, 0.70]}
    cos_a = {d: cosine(qa, v) for d, v in vecs_a.items()}
    assert cos_a["d2"] == pytest.approx(0.9623, abs=1e-4) and cos_a["d1"] == pytest.approx(0.9346, abs=1e-4)
    assert sorted(cos_a, key=lambda d: -cos_a[d]) == ["d2", "d1", "d4", "d5", "d3"]


def test_metrik():
    m = evaluate_query(["d2", "d1", "d4", "d5", "d3"], ["d1"], ks=(1, 3))
    assert (m["P@1"], m["R@1"], m["Hit@1"]) == (0, 0, 0)
    assert m["P@3"] == pytest.approx(1 / 3) and m["R@3"] == 1 and m["RR"] == 0.5
    assert reciprocal_rank(["x"] * 10 + ["d1"], ["d1"]) == 0.0
    assert mean([0.5, 0.25, 0]) == pytest.approx(0.25)


def test_korpus_induk():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "juknis_extracted_normalized.jsonl")
    chunks = load_chunks(path)
    assert len(chunks) == 92
    assert sum(c["chunk_id"].startswith("PKH_") for c in chunks) == 47
    assert any("cap jari" in c["teks"] for c in chunks if c["chunk_id"] == "PKH_p11_c2")


def test_cohen_kappa():
    # 40 pasangan: sama-sama relevan 8, sama-sama tidak 28, berbeda 2 + 2
    a = [1] * 8 + [0] * 28 + [1] * 2 + [0] * 2
    b = [1] * 8 + [0] * 28 + [0] * 2 + [1] * 2
    r = cohen_kappa(a, b)
    assert r["po"] == pytest.approx(0.9) and r["pe"] == pytest.approx(0.625)
    assert r["kappa"] == pytest.approx(0.7333, abs=1e-4)
