"""Uji wilcoxon_eksak: cocok dengan SciPy (tanpa ties) dan dengan contoh perhitungan manual Bab 4."""
import numpy as np
from scipy import stats as sps

from ragexp.stats import wilcoxon_eksak


def test_cocok_scipy_tanpa_ties():
    rng = np.random.default_rng(0)
    for m in (5, 8, 12, 15):
        x = rng.normal(size=m)
        y = x + rng.normal(size=m) + 0.3
        p_kita = wilcoxon_eksak(x, y)["p"]
        p_scipy = sps.wilcoxon(y - x, method="exact").pvalue
        assert abs(p_kita - p_scipy) < 1e-12


def test_tujuh_selisih_searah():
    # m = 7 selisih searah: p eksak dua sisi = 2 / 2^7 = 0,015625
    x = np.zeros(7)
    y = np.arange(1, 8) / 10
    h = wilcoxon_eksak(x, y)
    assert h["W"] == 0 and h["m"] == 7
    assert abs(h["p"] - 2 / 2 ** 7) < 1e-12


def test_selisih_nol_dikeluarkan():
    h = wilcoxon_eksak([0.5, 0.5, 1.0], [0.5, 1.0, 0.0])
    assert h["m"] == 2


def test_contoh_bab4_eksak():
    # data ilustratif Tabel 4.8 (Subbab 4.4.5): delapan selisih B - A searah, p eksak = 2/2^8 = 0,0078
    A = [0.5, 0.25, 1, 1 / 3, 0, 0.5, 0.2, 1, 1 / 3, 0.5]
    B = [1, 0.5, 1, 1, 1 / 3, 1, 0.5, 1, 0.5, 1]
    h = wilcoxon_eksak(A, B)
    assert h["W"] == 0 and h["m"] == 8
    assert abs(h["p"] - 0.0078125) < 1e-12
    # contoh dengan ties dan tanda campuran: W = 3,5; m = 5; p = 12/32 = 0,375
    x = [1, 0.5, 1, 1, 1 / 3, 1, 0.5, 1, 0.5, 1]
    y = [1, 1, 1, 1, 0.5, 0.5, 1, 1, 1, 1]
    h = wilcoxon_eksak(x, y)
    assert h["W"] == 3.5 and h["m"] == 5 and abs(h["p"] - 0.375) < 1e-12


def test_cocok_scipy_permutasi_lengkap_dengan_ties():
    # dengan ties, SciPy method="exact" memakai distribusi tanpa ties; pembanding yang tepat adalah
    # permutasi tanda lengkap (PermutationMethod dengan n_resamples tak hingga)
    x = np.array([1, 0.5, 1, 1, 1 / 3, 1, 0.5, 1, 0.5, 1])
    y = np.array([1, 1, 1, 1, 0.5, 0.5, 1, 1, 1, 1])
    d = y - x
    d = d[np.abs(d) > 1e-12]
    ref = sps.wilcoxon(d, method=sps.PermutationMethod(n_resamples=np.inf)).pvalue
    assert abs(wilcoxon_eksak(x, y)["p"] - ref) < 1e-12
