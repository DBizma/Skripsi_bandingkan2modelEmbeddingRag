"""Pemecahan ulang chunk agar setiap potongan muat batas 128 token IndoBERT (model card).

Aturan (disetujui 20 Okt 2026):
- potong di batas baris lalu kalimat; baru di batas kata bila satu kalimat masih terlalu panjang;
- label sumber "[Sumber: ... | Hal. ... | ...]" diulang di setiap potongan dan ikut dihitung;
- tanpa overlap, jadi tidak ada teks yang muncul di dua potongan;
- <br> diganti baris baru, garis pemisah tabel "|----|" dibuang, spasi ganda dirapatkan;
- chunk_id potongan = chunk_id induk + "_s<urutan>", contoh PKH_p11_c2_s2.
Korpus hasil pecahan dipakai sama untuk skenario A dan B.
"""
import re

MAX_TOKENS = 128
# Akhir kalimat: titik/tanda tanya/seru/titik koma setelah minimal 3 huruf atau angka,
# supaya penanda butir seperti "d." atau "1." tidak dianggap akhir kalimat.
SENT = re.compile(r"(?<=[A-Za-z0-9)\]]{3}[.!?;])\s+")
TABLE_RULE = re.compile(r"^\|?[\s\-:|]+\|?$")


def bersihkan(text):
    text = re.sub(r"<br\s*/?>", "\n", text)
    lines = []
    for line in text.split("\n"):
        if line.strip() and TABLE_RULE.match(line.strip()):
            continue
        lines.append(re.sub(r"[ \t]{2,}", " ", line))
    return "\n".join(lines)


def _units(body, fits):
    """Pecah body menjadi satuan (teks, penyambung) yang masing-masing lolos fits()."""
    out = []
    for line in body.split("\n"):
        if not line.strip():
            continue
        if fits(line):
            out.append((line, "\n"))
            continue
        for i, sent in enumerate(SENT.split(line)):
            join = " " if i else "\n"
            if fits(sent):
                out.append((sent, join))
                continue
            cur = ""
            for word in sent.split(" "):
                cand = f"{cur} {word}" if cur else word
                if fits(cand):
                    cur = cand
                    continue
                if cur:
                    out.append((cur, join))
                    join = " "
                cur = word
            if cur:
                out.append((cur, join))
    return out


def pecah(text, count_tokens, max_tokens=MAX_TOKENS):
    """Kembalikan daftar potongan teks; count_tokens(teks) = jumlah token termasuk [CLS] dan [SEP]."""
    text = bersihkan(text)
    if text.startswith("[Sumber") and "\n" in text:
        header, body = text.split("\n", 1)
        prefix = header + "\n"
    else:
        prefix, body = "", text
    fits = lambda t: count_tokens(prefix + t) <= max_tokens
    parts, cur = [], ""
    for unit, join in _units(body, fits):
        cand = cur + join + unit if cur else unit
        if fits(cand):
            cur = cand
        else:
            parts.append(cur)
            cur = unit
    if cur:
        parts.append(cur)
    return [prefix + p for p in parts]


def pecah_korpus(chunks, count_tokens, max_tokens=MAX_TOKENS):
    """chunks dari corpus.load_chunks (korpus induk). Kembalikan potongan beserta induknya."""
    out = []
    for c in chunks:
        parts = pecah(c["teks"], count_tokens, max_tokens)
        for i, teks in enumerate(parts, start=1):
            out.append({
                "chunk_id": f"{c['chunk_id']}_s{i}",
                "induk": c["chunk_id"],
                "dokumen": c["dokumen"],
                "halaman": c["halaman"],
                "judul_halaman": c["judul_halaman"],
                "jumlah_token": count_tokens(teks),
                "teks": teks,
            })
    return out
