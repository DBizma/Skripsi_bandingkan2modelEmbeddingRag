"""Demo tanya jawab sederhana untuk seminar hasil.

Alur: pertanyaan -> embedding query (model A) -> cari 5 potongan paling mirip (cosine)
      -> potongan dikirim ke LLM -> LLM menulis jawaban dengan nomor sumber.

Demo ini hanya untuk memperlihatkan cara kerja retrieval pada sistem RAG.
Jawaban LLM tidak dievaluasi dalam skripsi; yang dievaluasi hanya tahap retrieval.

Cara pakai (dari folder ini, venv aktif):
    python demo_tanya_jawab.py                          # mode tanya jawab, model A + LLM
    python demo_tanya_jawab.py --pertanyaan "Berapa uang PKH Plus setahun?"
    python demo_tanya_jawab.py --tanpa-llm              # hanya tampilkan potongan (tanpa jawaban LLM)
    python demo_tanya_jawab.py --model B --tanpa-llm    # cadangan tanpa internet (IndoBERT di laptop)

API key dibaca dari environment OPENAI_API_KEY atau dari berkas .env di folder ini
(isi satu baris: OPENAI_API_KEY=...). Berkas .env sudah masuk .gitignore, jangan diunggah.
"""
import argparse
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

from ragexp.corpus import load_chunks
from ragexp.dense import cosine_search

ROOT = Path(__file__).resolve().parent
KORPUS = ROOT / "data" / "korpus_128.jsonl"
VEKTOR_A = ROOT / "hasil" / "vektor_A_korpus.npy"      # vektor A yang dibekukan (4 Des 2026)
VEKTOR_B = ROOT / "hasil_demo" / "vektor_B_korpus.npy"  # dibuat sekali saat --model B pertama dipakai
MODEL_LLM = "gpt-5.4-mini"
# dipakai berurutan bila model di atas tidak tersedia di akun (nama model OpenAI bisa berganti)
MODEL_LLM_CADANGAN = ["gpt-4.1-mini", "gpt-4o-mini"]

CONTOH = [
    "Berapa uang PKH Plus yang didapat satu lansia dalam setahun?",
    "Siapa saja yang bisa mendapat bantuan ASPD?",
    "Bank apa yang dipakai untuk menyalurkan PKH Plus?",
    "Berapa besar bantuan ASPD tiap tahap?",
]

PERINTAH_LLM = (
    "Kamu membantu menjawab pertanyaan tentang Petunjuk Teknis PKH Plus dan Petunjuk Pelaksanaan ASPD "
    "Provinsi Jawa Timur tahun 2026. Jawab dalam bahasa Indonesia yang singkat dan jelas, hanya berdasarkan "
    "potongan dokumen yang diberikan. Tulis nomor potongan yang dipakai dalam kurung siku, misalnya [1]. "
    "Jika jawabannya tidak ada di potongan, katakan bahwa informasinya tidak ditemukan di dokumen."
)


def baca_env():
    """Ambil OPENAI_API_KEY dari berkas .env bila belum ada di environment."""
    f = ROOT / ".env"
    if os.environ.get("OPENAI_API_KEY") or not f.exists():
        return
    for baris in f.read_text(encoding="utf-8").splitlines():
        if baris.strip().startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = baris.split("=", 1)[1].strip().strip('"').strip("'")


def nama_dokumen(chunk_id):
    return "Juknis PKH Plus 2026" if chunk_id.startswith("PKH") else "Juklak ASPD 2026"


def isi_potongan(teks):
    """Buang baris label [Sumber: ...] di awal potongan, sisanya dipakai apa adanya."""
    baris = teks.split("\n")
    if baris and baris[0].startswith("[Sumber:"):
        baris = baris[1:]
    return " ".join(b.strip() for b in baris if b.strip())


def siapkan_model(nama, teks_korpus):
    """Kembalikan fungsi pengubah query menjadi vektor dan matriks vektor korpus."""
    if nama == "A":
        from ragexp.embed import OpenAIEmbedder
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY belum diisi. Buat berkas .env berisi OPENAI_API_KEY=... lalu jalankan lagi.")
        emb = OpenAIEmbedder()
        return (lambda q: emb.encode([q])[0]), np.load(VEKTOR_A)
    from ragexp.embed import TransformerEmbedder
    emb = TransformerEmbedder()
    if VEKTOR_B.exists():
        mat = np.load(VEKTOR_B)
    else:
        print("Menghitung vektor 271 potongan dengan IndoBERT (sekali saja, sekitar 1-3 menit)...")
        mat = emb.encode(teks_korpus)
        VEKTOR_B.parent.mkdir(exist_ok=True)
        np.save(VEKTOR_B, mat)
    return (lambda q: emb.encode([q])[0]), mat


def tanya_llm(pertanyaan, hasil, model_llm):
    from openai import NotFoundError, OpenAI
    konteks = "\n\n".join(
        f"[{i}] ({nama_dokumen(c['chunk_id'])}, hal. {c['halaman']}) {isi_potongan(c['teks'])}"
        for i, c in enumerate(hasil, start=1)
    )
    pesan = [
        {"role": "system", "content": PERINTAH_LLM},
        {"role": "user", "content": f"Potongan dokumen:\n{konteks}\n\nPertanyaan: {pertanyaan}"},
    ]
    client = OpenAI()
    for nama in [model_llm] + [m for m in MODEL_LLM_CADANGAN if m != model_llm]:
        try:
            resp = client.chat.completions.create(model=nama, messages=pesan)
            return nama, resp.choices[0].message.content.strip()
        except NotFoundError:
            continue  # model tidak ada di akun, coba model berikutnya
    raise RuntimeError("tidak ada model LLM yang tersedia")


def jawab(pertanyaan, ubah_query, mat, chunks, ids, args):
    t0 = time.perf_counter()
    try:
        vektor_query = ubah_query(pertanyaan)
    except Exception as e:  # API key salah, kuota habis, atau internet putus
        print(f"\nQuery tidak bisa diubah menjadi vektor ({type(e).__name__}: {str(e)[:120]}).")
        print("Cek API key dan internet, atau pakai cadangan: python demo_tanya_jawab.py --model B --tanpa-llm")
        return
    top_ids, skor = cosine_search(vektor_query, ids, mat, args.top_k)
    waktu = (time.perf_counter() - t0) * 1000
    per_id = {c["chunk_id"]: c for c in chunks}
    hasil = [per_id[i] for i in top_ids]

    print(f"\n{args.top_k} potongan teratas (model {args.model}, {waktu:.0f} ms):")
    for i, (c, s) in enumerate(zip(hasil, skor), start=1):
        print(f"  [{i}] {c['chunk_id']}  {nama_dokumen(c['chunk_id'])} hal. {c['halaman']}  skor {s:.3f}")
        print(textwrap.indent(textwrap.fill(isi_potongan(c["teks"])[:300] + " ...", 96), "      "))

    if args.tanpa_llm:
        return
    try:
        nama, teks = tanya_llm(pertanyaan, hasil, args.model_llm)
        print(f"\nJawaban ({nama}):")
        print(textwrap.indent(textwrap.fill(teks, 96), "  "))
    except Exception as e:  # internet putus, kuota habis, atau nama model salah
        print(f"  LLM tidak bisa dipanggil ({type(e).__name__}). Potongan di atas tetap bisa dibaca sebagai jawaban.")


def main():
    ap = argparse.ArgumentParser(description="Demo tanya jawab Juknis PKH Plus dan Juklak ASPD Jawa Timur 2026")
    ap.add_argument("--model", choices=["A", "B"], default="A", help="A = OpenAI (default), B = IndoBERT")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--tanpa-llm", action="store_true", help="hanya tampilkan potongan, tanpa jawaban LLM")
    ap.add_argument("--model-llm", default=MODEL_LLM)
    ap.add_argument("--pertanyaan", help="jawab satu pertanyaan lalu selesai")
    args = ap.parse_args()

    baca_env()
    chunks = load_chunks(KORPUS)
    ids = [c["chunk_id"] for c in chunks]
    ubah_query, mat = siapkan_model(args.model, [c["teks"] for c in chunks])
    assert mat.shape[0] == len(chunks) == 271, mat.shape

    if args.pertanyaan:
        jawab(args.pertanyaan, ubah_query, mat, chunks, ids, args)
        return

    print("Demo tanya jawab Juknis PKH Plus dan Juklak ASPD Provinsi Jawa Timur 2026")
    print("Contoh pertanyaan:")
    for q in CONTOH:
        print("  -", q)
    while True:
        try:
            q = input("\nPertanyaan (ketik keluar untuk berhenti): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("keluar", "exit", "q"):
            break
        if q:
            jawab(q, ubah_query, mat, chunks, ids, args)


if __name__ == "__main__":
    main()
