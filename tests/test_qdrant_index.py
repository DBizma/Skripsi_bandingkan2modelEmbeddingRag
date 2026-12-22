"""Koleksi Qdrant (mode lokal) harus menghasilkan urutan 10 besar yang sama dengan brute force."""
import numpy as np

from ragexp.dense import cosine_search, l2_normalize
from ragexp.qdrant_index import QdrantIndex


def test_qdrant_sama_dengan_bruteforce(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"d{i}" for i in range(271)]
    mat = l2_normalize(rng.normal(size=(271, 32)))
    qd = QdrantIndex(str(tmp_path / "qdrant"))
    assert qd.build("uji", ids, mat) == 271
    for _ in range(20):
        q = rng.normal(size=32)
        got_ids, got_sc = qd.search("uji", q, 10)
        exp_ids, exp_sc = cosine_search(q, ids, mat, 10)
        assert got_ids == exp_ids
        assert np.allclose(got_sc, exp_sc, atol=1e-5)
    qd.close()
