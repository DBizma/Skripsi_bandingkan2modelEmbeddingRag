import numpy as np


def mean_pooling(token_vectors, attention_mask):
    """Persamaan 2.3: rata-rata vektor token dengan bobot attention mask.

    token_vectors: array (L, d) atau (batch, L, d); attention_mask: (L,) atau (batch, L).
    """
    h = np.asarray(token_vectors, dtype=float)
    m = np.asarray(attention_mask, dtype=float)[..., None]
    return (h * m).sum(axis=-2) / np.clip(m.sum(axis=-2), 1e-9, None)


def l2_normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def cosine(u, v):
    """Persamaan 2.4."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def cosine_search(query_vec, doc_ids, doc_matrix, top_k=10):
    """Pencarian brute force dengan cosine, dipakai untuk mencocokkan hasil Qdrant."""
    q = l2_normalize(query_vec)
    D = l2_normalize(doc_matrix)
    sims = D @ q
    order = np.argsort(-sims, kind="stable")[:top_k]
    return [doc_ids[i] for i in order], sims[order].tolist()
