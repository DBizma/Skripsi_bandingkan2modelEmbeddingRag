import json

# Korpus induk: chunk yang telah disiapkan sebelumnya, tidak diubah
# (data/juknis_extracted_normalized.jsonl, SHA-256 ff1b970b...7583).
# Korpus eksperimen: induk dipecah agar muat 128 token (data/korpus_128.jsonl, lihat ragexp.chunking).
PREFIX = {"PKH Plus": "PKH", "ASPD": "ASPD"}


def chunk_id(meta):
    """Format chunk_id induk: <program>_p<halaman PDF>_c<urutan chunk>, contoh PKH_p11_c2.

    Halaman adalah nomor halaman berkas PDF (bukan nomor yang tercetak di dokumen).
    Potongan 128 token menambah _s<urutan>, contoh PKH_p11_c2_s2.
    """
    return f"{PREFIX[meta['nama_bansos']]}_p{meta['page_number']:02d}_c{meta['chunk_index']}"


def load_chunks(path):
    """Muat korpus induk (format asli) atau korpus potongan (baris sudah punya chunk_id)."""
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "chunk_id" in row:
                chunks.append(row)
                continue
            meta = row["metadata"]
            chunks.append({
                "chunk_id": chunk_id(meta),
                "dokumen": meta["sumber"],
                "halaman": meta["page_number"],
                "judul_halaman": meta.get("judul_halaman", ""),
                "teks": row["text"],
            })
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id tidak unik"
    return chunks
