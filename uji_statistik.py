"""Uji Wilcoxon signed-rank eksak satu pasangan (B - A) atas skor per query di hasil/skor_per_query.csv.

Metrik utama (konfirmatori) = MRR (RR per query), alpha 0,05. Metrik lain (P@K, R@K, Hit@K) pendukung.
Hanya satu pasangan yang diuji, jadi tidak ada uji Friedman dan tidak ada koreksi Holm-Bonferroni.
SciPy hanya pembanding, bukan dasar keputusan.

    python uji_statistik.py   -> hasil/uji_statistik.json dan hasil/uji_statistik.csv
"""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from ragexp.stats import wilcoxon_eksak

ROOT = Path(__file__).resolve().parent
ALPHA = 0.05
METRIK_UTAMA = "RR"


def hitung(skor_a, skor_b, metrik):
    """skor_a, skor_b: dict metrik -> array skor per query (urutan query sama). Selisih d = B - A."""
    out = {}
    for m in metrik:
        a, b = np.asarray(skor_a[m], float), np.asarray(skor_b[m], float)
        e = wilcoxon_eksak(a, b)
        d = b - a
        out[m] = {"rata2_A": float(a.mean()), "rata2_B": float(b.mean()), "selisih_rata2_B_A": float(d.mean()),
                  "B_lebih_baik": int((d > 1e-12).sum()), "A_lebih_baik": int((d < -1e-12).sum()),
                  "sama": int((np.abs(d) <= 1e-12).sum()), "m": e["m"], "W+": e["W+"], "W-": e["W-"],
                  "W": e["W"], "p_eksak": e["p"],
                  "signifikan": bool(e["p"] < ALPHA), "peran": "utama" if m == METRIK_UTAMA else "pendukung"}
        try:
            from scipy import stats as sps
            dd = d[np.abs(d) > 1e-12]
            out[m]["p_scipy_permutasi"] = float(sps.wilcoxon(dd, method=sps.PermutationMethod(n_resamples=np.inf)).pvalue)
        except Exception as ex:  # SciPy opsional
            out[m]["p_scipy_permutasi"] = str(ex)
    return out


def main():
    sumber = ROOT / "hasil" / "skor_per_query.csv"
    baris = list(csv.DictReader(open(sumber, encoding="utf-8")))
    metrik = [k for k in baris[0] if k not in ("skenario", "query_id", "kategori")]
    qids = sorted({b["query_id"] for b in baris})
    # CSV menyimpan skor 6 desimal (1/3 -> 0.333333). Skor dikembalikan ke pecahan aslinya (penyebut <= 100)
    # supaya selisih yang seharusnya sama (ties) tetap sama, seperti pada jalankan_eksperimen.py.
    pecahan = lambda x: float(Fraction(x).limit_denominator(100))
    ambil = lambda s, m: [pecahan(next(b[m] for b in baris if b["skenario"] == s and b["query_id"] == q)) for q in qids]
    skor = {s: {m: ambil(s, m) for m in metrik} for s in ("A", "B")}
    uji = hitung(skor["A"], skor["B"], metrik)
    hasil = {"sumber": "hasil/skor_per_query.csv", "sha256_sumber": hashlib.sha256(sumber.read_bytes()).hexdigest(),
             "n_query": len(qids), "pasangan": "B - A", "alpha": ALPHA, "metrik_utama": "RR (MRR)", "uji": uji}
    (ROOT / "hasil" / "uji_statistik.json").write_text(json.dumps(hasil, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(ROOT / "hasil" / "uji_statistik.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metrik", "peran", "rata2_A", "rata2_B", "selisih_B_A", "A_lebih_baik", "B_lebih_baik", "sama",
                    "m", "W", "p_eksak", "signifikan"])
        for m, v in uji.items():
            w.writerow([m, v["peran"], round(v["rata2_A"], 4), round(v["rata2_B"], 4), round(v["selisih_rata2_B_A"], 4),
                        v["A_lebih_baik"], v["B_lebih_baik"], v["sama"], v["m"], v["W"], round(v["p_eksak"], 4),
                        int(v["signifikan"])])
    print(f"{'metrik':8}{'A':>8}{'B':>8}{'B-A':>9}{'m':>4}{'W':>7}{'p eksak':>10}")
    for m in ("P@5", "R@5", "Hit@5", "RR"):
        v = uji[m]
        print(f"{m:8}{v['rata2_A']:8.4f}{v['rata2_B']:8.4f}{v['selisih_rata2_B_A']:+9.4f}{v['m']:4d}{v['W']:7.1f}"
              f"{v['p_eksak']:10.4f} {'signifikan' if v['signifikan'] else '-'}")


if __name__ == "__main__":
    main()
