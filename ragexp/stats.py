"""Uji statistik versi 2 model: Wilcoxon signed-rank eksak dan Cohen's kappa untuk kesepakatan dua annotator."""
import numpy as np


def _rankdata(values):
    """Peringkat naik dengan peringkat rata-rata untuk nilai yang sama."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def cohen_kappa(a, b):
    """Cohen's kappa (Persamaan 2.12) untuk dua annotator; a, b = label relevansi 0/1 per pasangan query-chunk."""
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in np.union1d(a, b))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"po": po, "pe": pe, "kappa": kappa}


def wilcoxon_eksak(x, y):
    """Wilcoxon signed-rank EKSAK (Persamaan 2.10 dan 2.11), selisih d = y - x.

    Dipakai untuk m < 25 (revisi Desember 2026). Selisih nol dikeluarkan; peringkat
    ties memakai peringkat rata-rata seperti pada data. Di bawah H0 setiap selisih
    bertanda + atau - dengan peluang 1/2, sehingga ada 2^m kombinasi tanda yang sama
    mungkin. p dua sisi = proporsi kombinasi yang W-nya sama ekstrem atau lebih ekstrem
    daripada W teramati. Tanpa ties hasilnya sama dengan SciPy method="exact"; dengan ties sama dengan
    SciPy method=PermutationMethod(n_resamples=np.inf) (permutasi tanda lengkap).
    """
    d = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    d = d[np.abs(d) > 1e-12]
    m = len(d)
    if m == 0:
        return {"W+": 0.0, "W-": 0.0, "W": 0.0, "m": 0, "p": 1.0}
    r = _rankdata(np.abs(d))
    r2 = np.rint(r * 2).astype(int)          # peringkat x2 agar bilangan bulat (ties = .5)
    total = int(r2.sum())
    w_pos2 = int(r2[d > 0].sum())
    w_obs2 = min(w_pos2, total - w_pos2)
    dist = {0: 1}                             # banyak kombinasi tanda untuk tiap jumlah W+ (x2)
    for ri in r2:
        baru = {}
        for k, v in dist.items():
            baru[k] = baru.get(k, 0) + v              # selisih ini bertanda -
            baru[k + int(ri)] = baru.get(k + int(ri), 0) + v  # selisih ini bertanda +
        dist = baru
    ekstrem = sum(v for k, v in dist.items() if min(k, total - k) <= w_obs2)
    p = min(1.0, ekstrem / 2 ** m)
    return {"W+": w_pos2 / 2, "W-": (total - w_pos2) / 2, "W": w_obs2 / 2, "m": m, "p": p}
