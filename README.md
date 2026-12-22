# eksperimen-rag-2model

Kode eksperimen skripsi: perbandingan model embedding multibahasa dan model embedding bahasa Indonesia
pada tahap retrieval sistem Retrieval-Augmented Generation (RAG), dengan studi kasus dokumen petunjuk
bantuan sosial Jawa Timur (Juknis PKH Plus dan Juklak ASPD tahun 2026).

| Skenario | Model | Keterangan |
|---|---|---|
| A | OpenAI `text-embedding-3-small` | model embedding multibahasa, vektor jadi dari API |
| B | `LazarusNLP/all-indobert-base-v4` | model embedding bahasa Indonesia, mean pooling + normalisasi L2, batas 128 token (model card) |

Hanya tahap retrieval yang dievaluasi; tahap generation tidak dievaluasi. Kedua skenario memakai korpus,
query, ground truth, kedalaman pencarian (10), dan ukuran kemiripan (cosine) yang sama.

Aturan kode: tanpa LangChain/LlamaIndex. Inti metode ditulis sendiri; library hanya untuk memuat model,
API OpenAI, Qdrant, dan NumPy. SciPy hanya dipakai sebagai pembanding di tes.

## Isi
- `ragexp/dense.py`: mean pooling, normalisasi L2, cosine, pencarian brute force
- `ragexp/embed.py`: pemanggilan model A (OpenAI) dan B (IndoBERT via transformers)
- `ragexp/qdrant_index.py`: koleksi `embedding_A` dan `embedding_B` di Qdrant (mode lokal, jarak cosine)
- `ragexp/metrics.py`: Precision@K, Recall@K, Hit@K, Reciprocal Rank (MRR = rata-rata RR)
- `ragexp/stats.py`: Wilcoxon signed-rank eksak (`wilcoxon_eksak`), Cohen's kappa
- `ragexp/chunking.py`, `ragexp/corpus.py`, `buat_korpus_128.py`: pembuatan korpus 271 potongan <= 128 token
- `jalankan_eksperimen.py`: eksperimen utama 20 query x 2 skenario
- `uji_statistik.py`: uji Wilcoxon eksak B - A dari `hasil/skor_per_query.csv` (tanpa menjalankan model)
- `coba_query.py`: coba satu query, tampilkan 10 teratas
- `demo_tanya_jawab.py`: demo tanya jawab untuk seminar hasil (model A + jawaban LLM, jawaban tidak dievaluasi)
- `main.py`: pintu masuk demo (`python main.py`), otomatis memakai Python venv bila perlu
- `demo_bandingkan.py`: demo seminar hasil, 5 potongan teratas model A dan model B berdampingan (tanda [R] = relevan); `--cek` mencocokkan peringkat dengan hasil resmi
- `tests/`: pencocokan dengan perhitungan manual dan dengan SciPy

## Data (`data/`)
- `juknis_extracted_normalized.jsonl`: korpus induk 92 chunk (PKH Plus 47, ASPD 45) yang telah disiapkan sebelumnya
- `korpus_128.jsonl`: korpus eksperimen 271 potongan (PKH Plus 151, ASPD 120), tiap potongan <= 128 token IndoBERT,
  tanpa overlap, label sumber diulang di tiap potongan
- `queries.jsonl`: 20 query uji (10 PKH Plus, 10 ASPD, 5 kategori)
- `ground_truth.jsonl`: 41 potongan relevan, hasil penilaian dua annotator independen dan adjudikasi
- `kandidat_pool.json`: kandidat yang dinilai annotator (pooling kandidat dari hasil teratas beberapa sistem
  retrieval pada tahap penyusunan ground truth)

`jalankan_eksperimen.py` memeriksa SHA-256 `korpus_128.jsonl`, `queries.jsonl`, dan `ground_truth.jsonl`
sebelum berjalan, jadi perubahan sekecil apa pun pada data akan terdeteksi.

## Menjalankan
    python -m venv .venv
    .venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    python -m pytest -q tests
    python jalankan_eksperimen.py --vektor-tersimpan
    python uji_statistik.py

`--vektor-tersimpan` memakai vektor A yang dibekukan (`hasil/vektor_A_korpus.npy`, `hasil/vektor_A_query.npy`).
API OpenAI tidak sepenuhnya deterministik, sehingga hasil resmi memakai vektor beku ini. Tanpa opsi itu,
API dipanggil lagi dan membutuhkan `OPENAI_API_KEY` di environment (jangan pernah menulis API key di kode
atau berkas repo). Model B diunduh otomatis dari Hugging Face saat pertama dijalankan.

## Hasil (`hasil/`)
`hasil_eksperimen.json` (semua angka, lingkungan, waktu jalan resmi), `komputasi_laptop_11des2026.json` (waktu komputasi di laptop, sumber Tabel 6.8 naskah), `skor_per_query.csv`, `peringkat_top10.jsonl`,
`uji_statistik.json` / `.csv`.

Rata-rata 20 query, K = 5:

| Skenario | P@5 | R@5 | Hit@5 | MRR |
|---|---|---|---|---|
| A | 0,230 | 0,666 | 0,850 | 0,750 |
| B | 0,150 | 0,456 | 0,650 | 0,475 |

Uji Wilcoxon signed-rank eksak dua sisi, satu pasangan (B - A), alpha 0,05. MRR adalah metrik utama;
metrik lain pendukung. Karena hanya satu pasangan, tidak ada uji Friedman dan tidak ada koreksi Holm-Bonferroni.

| Metrik | Selisih B - A | m (selisih tak nol) | W | p eksak |
|---|---|---|---|---|
| MRR (utama) | -0,275 | 14 | 12,5 | 0,0089 |
| P@5 | -0,080 | 11 | 7,0 | 0,0195 |
| R@5 | -0,210 | 11 | 12,5 | 0,0693 |
| Hit@5 | -0,200 | 6 | 3,5 | 0,2188 |

Hasil Qdrant sama dengan pencarian brute force pada 20/20 query untuk kedua koleksi, dan tidak ada potongan
di 10 teratas yang berada di luar kandidat pooling.

Catatan keterbatasan: A dan B berbeda bukan hanya pada bahasa data latih, tetapi juga pada ukuran model,
data latih, dimensi vektor (1.536 vs 768), dan batas panjang masukan (B dibatasi 128 token). Perbedaan hasil
karena itu tidak dapat dikaitkan hanya pada faktor bahasa.

## Demo tanya jawab (untuk seminar hasil)
Demo ini hanya memperlihatkan alur RAG. Jawaban LLM tidak dievaluasi dalam penelitian.

    # sekali saja: buat berkas .env di folder ini berisi satu baris
    # OPENAI_API_KEY=isi_key_kamu
    python demo_tanya_jawab.py                        # tanya jawab, model A + LLM
    python demo_tanya_jawab.py --tanpa-llm            # hanya 5 potongan teratas
    python demo_tanya_jawab.py --model B --tanpa-llm  # cadangan tanpa internet (IndoBERT)

Model A memakai vektor korpus yang dibekukan (`hasil/vektor_A_korpus.npy`); hanya query yang dikirim ke API.
Model LLM default `gpt-5.4-mini`; bila tidak tersedia di akun, program mencoba `gpt-4.1-mini` lalu `gpt-4o-mini`
(bisa diganti dengan `--model-llm nama_model`). Untuk model B, vektor korpus dihitung sekali lalu disimpan di
`hasil_demo/` (tidak ikut diunggah, lihat `.gitignore`).
