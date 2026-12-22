"""Uji pemecahan ulang chunk (ragexp.chunking) dan berkas data/korpus_128.jsonl."""
import json
import os
import re

from ragexp.chunking import bersihkan, pecah
from ragexp.corpus import load_chunks

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
INDUK = load_chunks(os.path.join(DATA, "juknis_extracted_normalized.jsonl"))
POTONGAN = load_chunks(os.path.join(DATA, "korpus_128.jsonl"))


def kata(text):
    """Penghitung token sederhana untuk tes: satu kata = satu token, ditambah [CLS] dan [SEP]."""
    return len(text.split()) + 2


def rapat(text):
    return re.sub(r"\s+", " ", text).strip()


def test_batas_dan_label():
    teks = "[Sumber: Juknis | Hal. 1]\n" + " ".join(f"Kalimat ke {i} selesai." for i in range(30))
    parts = pecah(teks, kata, max_tokens=20)
    assert len(parts) > 1
    assert all(kata(p) <= 20 for p in parts)
    assert all(p.startswith("[Sumber: Juknis | Hal. 1]\n") for p in parts)


def test_tidak_memotong_kalimat_bila_muat():
    teks = "[Sumber: X]\nSatu dua tiga empat. Lima enam tujuh delapan. Sembilan sepuluh sebelas."
    assert pecah(teks, kata, max_tokens=10) == [
        "[Sumber: X]\nSatu dua tiga empat.",
        "[Sumber: X]\nLima enam tujuh delapan.",
        "[Sumber: X]\nSembilan sepuluh sebelas.",
    ]


def test_bersihkan():
    assert bersihkan("a<br>b\n|----|---|\n| x  |  y |") == "a\nb\n| x | y |"


def test_korpus_128():
    assert len(INDUK) == 92 and len(POTONGAN) == 271
    assert max(p["jumlah_token"] for p in POTONGAN) <= 128
    assert {p["induk"] for p in POTONGAN} == {c["chunk_id"] for c in INDUK}
    assert [k for k in (p["chunk_id"] for p in POTONGAN) if k.startswith("PKH_p11_c2_")] == [
        "PKH_p11_c2_s1", "PKH_p11_c2_s2", "PKH_p11_c2_s3"]


def test_tidak_ada_teks_hilang_atau_dobel():
    """Isi potongan (tanpa label sumber) bila disambung kembali sama dengan isi induk yang dibersihkan."""
    for c in INDUK:
        anak = [p for p in POTONGAN if p["induk"] == c["chunk_id"]]
        head = c["teks"].split("\n", 1)[0] + "\n"
        body = rapat(" ".join(p["teks"][len(head):] for p in anak))
        assert body == rapat(bersihkan(c["teks"]).split("\n", 1)[1]), c["chunk_id"]
