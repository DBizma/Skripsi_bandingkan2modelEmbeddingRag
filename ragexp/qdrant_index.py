"""Koleksi vektor pada Qdrant (infrastruktur penyimpanan dan pencarian, Tabel 4.9 dan 4.10).

Satu koleksi per skenario (embedding_A, embedding_B) dengan jarak cosine dan pengaturan
indeks bawaan. Qdrant dijalankan dalam mode lokal (tersimpan di folder, tanpa server terpisah).
Hasilnya dicocokkan dengan pencarian brute force ragexp.dense.cosine_search.
"""
import os
import shutil

import numpy as np


class QdrantIndex:
    def __init__(self, path):
        from qdrant_client import QdrantClient
        if os.path.exists(path):
            shutil.rmtree(path)
        self.path = path
        self.client = QdrantClient(path=path)

    def build(self, name, ids, matrix):
        from qdrant_client.models import Distance, PointStruct, VectorParams
        matrix = np.asarray(matrix, dtype=float)
        self.client.create_collection(name, vectors_config=VectorParams(size=matrix.shape[1],
                                                                        distance=Distance.COSINE))
        points = [PointStruct(id=i, vector=v.tolist(), payload={"chunk_id": cid})
                  for i, (cid, v) in enumerate(zip(ids, matrix))]
        self.client.upsert(name, points=points, wait=True)
        return self.client.count(name).count

    def search(self, name, query_vec, top_k=10):
        res = self.client.query_points(name, query=np.asarray(query_vec, dtype=float).tolist(),
                                       limit=top_k, with_payload=True).points
        return [p.payload["chunk_id"] for p in res], [float(p.score) for p in res]

    def size_mb(self, name):
        """Ukuran berkas koleksi pada disk (MB)."""
        folder, total = os.path.join(self.path, "collection", name), 0
        for root, _, files in os.walk(folder):
            total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        return total / 1e6

    def close(self):
        self.client.close()
