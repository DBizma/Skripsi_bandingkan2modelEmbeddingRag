"""Demo seminar hasil: bandingkan retrieval model A (OpenAI) dan model B (IndoBERT) berdampingan.

Untuk satu pertanyaan, program menampilkan 5 potongan teratas dari kedua model sekaligus.
Bila pertanyaan termasuk 20 query uji, potongan yang relevan menurut ground truth diberi tanda [R]
dan reciprocal rank (RR) kedua model ditampilkan, sama seperti cara skor di Bab 6 dihitung.

Cara pakai (dari folder ini, venv aktif):
    python demo_bandingkan.py                    # menu: pilih nomor query uji atau ketik pertanyaan sendiri
    python demo_bandingkan.py --query PKH_008    # langsung satu query uji
    python demo_bandingkan.py --cek              # cocokkan peringkat kedua model dengan hasil resmi (20 query)
    python demo_bandingkan.py --llm              # tambahkan jawaban LLM dari 5 potongan model A (butuh API key)

Tanpa internet pun query uji tetap jalan:
  - model A memakai vektor query dan vektor korpus yang dibekukan 4 Desember 2026 (hasil/*.npy);
  - model B dihitung langsung oleh IndoBERT di laptop. Bila IndoBERT gagal dimuat, program memakai
    peringkat resmi yang tersimpan di hasil/peringkat_top10.jsonl dan memberi tahu hal itu.
Pertanyaan bebas (di luar 20 query) untuk model A butuh OPENAI_API_KEY (environment atau berkas .env).
"""
import argparse
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

from ragexp.corpus import load_chunks
from ragexp.dense import cosine_search

ROOT = Path(__file__).resolve().parent
DATA, HASIL = ROOT / "data", ROOT / "hasil"
VEKTOR_B = ROOT / "hasil_demo" / "vektor_B_korpus.npy"  # dibuat sekali, lalu dipakai ulang
TOP = 5
LEBAR = 48  # lebar satu kolom tabel


def baca_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(b) for b in f if b.strip()]


def baca_env():
    f = ROOT / ".env"
    if os.environ.get("OPENAI_API_KEY") or not f.exists():
        return
    for baris in f.read_text(encoding="utf-8").splitlines():
        if baris.strip().startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = baris.split("=", 1)[1].strip().strip('"').strip("'")


def isi_potongan(teks):
    baris = [b.strip() for b in teks.split("\n") if b.strip()]
    if baris and baris[0].startswith("[Sumber:"):
        baris = baris[1:]
    return re.sub(r"(\s*\|\s*)+", " | ", " ".join(baris)).strip(" |")


def label(c):
    dok = "PKH Plus" if c["chunk_id"].startswith("PKH") else "ASPD"
    return f"{dok} hal.{c['halaman']}"


class Demo:
    def __init__(self):
        self.chunks = load_chunks(DATA / "korpus_128.jsonl")
        self.ids = [c["chunk_id"] for c in self.chunks]
        self.per_id = {c["chunk_id"]: c for c in self.chunks}
        self.queries = baca_jsonl(DATA / "queries.jsonl")
        self.qidx = {q["query_id"]: i for i, q in enumerate(self.queries)}
        self.gt = {r["query_id"]: set(r["relevan"]) for r in baca_jsonl(DATA / "ground_truth.jsonl")}
        self.resmi = {(r["skenario"], r["query_id"]): r["peringkat"] for r in baca_jsonl(HASIL / "peringkat_top10.jsonl")}
        self.mat_a = np.load(HASIL / "vektor_A_korpus.npy")
        self.q_a = np.load(HASIL / "vektor_A_query.npy")
        assert self.mat_a.shape[0] == len(self.chunks) == 271 and self.q_a.shape[0] == len(self.queries) == 20
        self._b = None       # (embedder, matriks) setelah dimuat
        self._b_gagal = None
        self._a_api = None

    # ---------- model B ----------
    def siapkan_b(self):
        if self._b or self._b_gagal:
            return self._b
        try:
            from ragexp.embed import TransformerEmbedder
            print("Memuat IndoBERT (LazarusNLP/all-indobert-base-v4)...")
            emb = TransformerEmbedder()
            if VEKTOR_B.exists():
                mat = np.load(VEKTOR_B)
            else:
                print("Menghitung vektor 271 potongan dengan IndoBERT (sekali saja, sekitar 1-3 menit)...")
                mat = emb.encode([c["teks"] for c in self.chunks])
                VEKTOR_B.parent.mkdir(exist_ok=True)
                np.save(VEKTOR_B, mat)
            self._b = (emb, mat)
        except Exception as e:  # torch/transformers tidak ada, model belum terunduh dan tanpa internet
            self._b_gagal = f"{type(e).__name__}: {str(e)[:100]}"
            print(f"IndoBERT tidak bisa dimuat ({self._b_gagal}).")
        return self._b

    # ---------- pencarian ----------
    def cari(self, model, pertanyaan, qid=None):
        """Kembalikan (daftar (chunk_id, skor) 10 teratas, keterangan sumber, waktu ms)."""
        t0 = time.perf_counter()
        if model == "A":
            if qid:
                vq = self.q_a[self.qidx[qid]]
                ket = "vektor beku 4 Des 2026"
            else:
                if not os.environ.get("OPENAI_API_KEY"):
                    return None, "butuh OPENAI_API_KEY untuk pertanyaan bebas", 0
                try:
                    if self._a_api is None:
                        from ragexp.embed import OpenAIEmbedder
                        self._a_api = OpenAIEmbedder()
                    vq = self._a_api.encode([pertanyaan])[0]
                except Exception as e:
                    return None, f"API gagal ({type(e).__name__})", 0
                ket = "API OpenAI"
            mat = self.mat_a
        else:
            b = self.siapkan_b()
            if b is None:
                if qid:
                    hasil = [(r["chunk_id"], r["skor"]) for r in self.resmi[("B", qid)]]
                    return hasil, "peringkat resmi tersimpan", 0
                return None, "IndoBERT tidak tersedia", 0
            emb, mat = b
            vq = emb.encode([pertanyaan])[0]
            ket = "IndoBERT di laptop"
        top, skor = cosine_search(vq, self.ids, mat, 10)
        return list(zip(top, [float(s) for s in skor])), ket, (time.perf_counter() - t0) * 1000

    # ---------- tampilan ----------
    def tampilkan(self, pertanyaan, qid=None, pakai_llm=False):
        rel = self.gt.get(qid, set())
        print("\n" + "=" * 98)
        print(f"Pertanyaan{' ' + qid if qid else ''}: {pertanyaan}")
        print("INPUT  : pertanyaan diterima" + (f" (query uji {qid}, punya ground truth)" if qid else " (pertanyaan bebas, tanpa ground truth)"))
        hasil = {}
        for n, m in enumerate(("A", "B"), start=1):
            print(f"PROSES : [{n}/3] model {m} mengubah pertanyaan menjadi vektor, lalu mencari 271 potongan ...", flush=True)
            hasil[m] = self.cari(m, pertanyaan, qid)
        print("PROSES : [3/3] mengurutkan skor cosine dan menyusun tabel ... selesai")
        print("OUTPUT : 5 potongan teratas tiap model")
        for m, nama in (("A", "OpenAI text-embedding-3-small"), ("B", "IndoBERT all-indobert-base-v4")):
            h, ket, ms = hasil[m]
            waktu = f", {ms:.0f} ms" if ms else ""
            print(f"  Model {m} = {nama} ({ket}{waktu})")
        print("-" * 98)
        print(f"{'No':<4}{'MODEL A (multibahasa)':<{LEBAR + 2}}{'MODEL B (khusus bahasa Indonesia)':<{LEBAR}}")

        def sel(h, i):
            if h is None:
                return "-"
            cid, s = h[i]
            tanda = "[R] " if cid in rel else "    "
            return f"{tanda}{cid:<16}{label(self.per_id[cid]):<16}{s:.3f}"

        for i in range(TOP):
            print(f"{i + 1:<4}{sel(hasil['A'][0], i):<{LEBAR + 2}}{sel(hasil['B'][0], i):<{LEBAR}}")
        print("-" * 98)

        for m in ("A", "B"):
            h = hasil[m][0]
            if h:
                c = self.per_id[h[0][0]]
                print(f"Potongan peringkat 1 model {m} ({label(c)}):")
                print(textwrap.indent(textwrap.fill(isi_potongan(c["teks"])[:260] + " ...", 94), "    "))

        if qid:
            print("-" * 98)
            print("CEK OUTPUT: dibandingkan dengan ground truth (label dua anotator)")
            for m in ("A", "B"):
                h = hasil[m][0]
                if h is None:
                    continue
                rank = next((i + 1 for i, (cid, _) in enumerate(h) if cid in rel), None)
                rr = 1 / rank if rank else 0.0
                posisi = f"di peringkat {rank}" if rank else "tidak ditemukan sampai peringkat 10"
                print(f"Model {m}: potongan relevan pertama {posisi}, RR = {rr:.3f}")
            q = self.queries[self.qidx[qid]]
            print("Jawaban yang seharusnya ditemukan (fakta kunci ground truth):")
            print(textwrap.indent(textwrap.fill(q["fakta_kunci"], 94), "    "))

        else:
            print("-" * 98)
            print("CEK OUTPUT: pertanyaan bebas tidak punya ground truth; baca potongan peringkat 1 dan nilai sendiri.")

        if pakai_llm and hasil["A"][0]:
            from demo_tanya_jawab import tanya_llm
            try:
                nama, teks = tanya_llm(pertanyaan, [self.per_id[c] for c, _ in hasil["A"][0][:TOP]], "gpt-5.4-mini")
                print(f"Jawaban LLM ({nama}) dari 5 potongan model A (tidak dievaluasi di skripsi):")
                print(textwrap.indent(textwrap.fill(teks, 94), "    "))
            except Exception as e:
                print(f"LLM tidak bisa dipanggil ({type(e).__name__}).")

    def cek(self):
        """Bandingkan 10 teratas hasil hitung ulang dengan peringkat resmi untuk 20 query."""
        for m in ("A", "B"):
            sama = 0
            for q in self.queries:
                h, ket, _ = self.cari(m, q["query"], q["query_id"])
                resmi = [r["chunk_id"] for r in self.resmi[(m, q["query_id"])]]
                sama += [c for c, _ in h] == resmi
            print(f"Model {m} ({ket}): urutan 10 teratas sama dengan hasil resmi pada {sama} dari 20 query")

    def menu(self, pakai_llm):
        print("Demo perbandingan retrieval: Juknis PKH Plus dan Juklak ASPD Provinsi Jawa Timur 2026")
        while True:
            print("\nQuery uji:")
            for i, q in enumerate(self.queries, start=1):
                print(f"  {i:>2}. {q['query_id']:<9}{q['query'][:80]}")
            try:
                masuk = input("\nKetik nomor query (1-20), pertanyaan sendiri, atau 'keluar': ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if masuk.lower() in ("keluar", "exit", "q"):
                break
            if masuk.isdigit() and 1 <= int(masuk) <= 20:
                q = self.queries[int(masuk) - 1]
                self.tampilkan(q["query"], q["query_id"], pakai_llm)
            elif masuk:
                self.tampilkan(masuk, None, pakai_llm)
            try:
                input("\n(Enter untuk kembali ke daftar)")
            except (EOFError, KeyboardInterrupt):
                break


def main():
    ap = argparse.ArgumentParser(description="Demo perbandingan retrieval model A dan model B")
    ap.add_argument("--query", help="ID query uji, misalnya PKH_008")
    ap.add_argument("--pertanyaan", help="pertanyaan bebas, jalankan sekali lalu selesai")
    ap.add_argument("--cek", action="store_true", help="cocokkan peringkat dengan hasil resmi")
    ap.add_argument("--llm", action="store_true", help="tambahkan jawaban LLM dari potongan model A")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    baca_env()
    demo = Demo()
    if args.cek:
        demo.cek()
    elif args.query:
        q = demo.queries[demo.qidx[args.query.upper()]]
        demo.tampilkan(q["query"], q["query_id"], args.llm)
    elif args.pertanyaan:
        demo.tampilkan(args.pertanyaan, None, args.llm)
    else:
        demo.menu(args.llm)


if __name__ == "__main__":
    main()
