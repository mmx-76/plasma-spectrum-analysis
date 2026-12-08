"""Peak finding, NIST assignment and resolution measurement on hand-made spectra."""
import numpy as np
import pandas as pd

from plasma_oes.lines import assign_peaks, find_emission_peaks, line_fwhm

WL = np.linspace(200.0, 1080.0, 3072)          # ~0.287 nm per pixel, like the real detector


def gaussian_spectrum(lines_nm_height, sigma_nm=0.7, noise=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    spec = np.full_like(WL, 0.01) + rng.normal(0, noise, WL.size)
    for lam, h in lines_nm_height:
        spec += h * np.exp(-0.5 * ((WL - lam) / sigma_nm) ** 2)
    return spec


def nist_table(rows):
    df = pd.DataFrame(rows, columns=["species", "wavelength_nm", "rel_intensity"])
    df["element"] = df["species"].str.split().str[0]
    df["ion"] = df["species"].str.split().str[1]
    df["Aki_s-1"] = np.nan
    df["Ek_eV"] = 13.0
    return df


def test_peaks_found_with_subpixel_accuracy():
    truth = [(450.0, 0.2), (700.0, 1.0), (811.53, 0.6)]
    peaks = find_emission_peaks(gaussian_spectrum(truth))
    found = np.interp(peaks["pixel"], np.arange(WL.size), WL)
    for lam, _ in truth:
        assert np.min(np.abs(found - lam)) < 0.05          # well under one pixel (0.29 nm)


def test_assignment_respects_chemistry_molecules_and_second_order():
    nist = nist_table([("Ar I", 811.5311, 35000), ("O I", 777.194, 870), ("F I", 811.60, 50),
                       ("O I", 430.0, 300), ("Ar II", 434.8, 800)])
    spec = gaussian_spectrum([(811.53, 1.0), (777.19, 0.5), (516.5, 0.2), (430.0, 0.3), (860.0, 0.05)])
    peaks = find_emission_peaks(spec)
    tbl = assign_peaks(peaks, WL, nist, "Ar/O2")

    def at(nm):
        return tbl.iloc[int(np.argmin(np.abs(tbl["peak_nm"] - nm)))]

    assert at(811.53)["species"] == "Ar I"                         # F is not in an Ar/O2 plasma
    assert at(777.19)["species"] == "O I"
    assert at(516.5)["kind"] == "unassigned"                       # no carbon, so no C2 Swan band
    assert at(860.0)["kind"] == "2nd diffraction order"             # 2 x 430.0 nm, weaker than its parent
    # the same peaks in a CF4/O2 plasma: 811.6 cannot be argon, and 516.5 is the C2 (0,0) head
    tbl_cf4 = assign_peaks(peaks, WL, nist, "CF4/O2")
    assert "Ar I" not in set(tbl_cf4["species"])
    c2 = tbl_cf4.iloc[int(np.argmin(np.abs(tbl_cf4["peak_nm"] - 516.5)))]
    assert c2["species"].startswith("C2") and c2["confidence"] == "tentative"


def test_fwhm_of_a_gaussian_line():
    sigma = 0.72
    res = line_fwhm(gaussian_spectrum([(763.5, 1.0)], sigma_nm=sigma, noise=0), WL)
    assert abs(res["fwhm_nm"] - 2.3548 * sigma) < 0.05
    assert abs(res["line_nm"] - 763.5) < 0.3


def test_impurity_line_needs_its_strongest_line_and_confidence_is_reported():
    nist = nist_table([("H I", 656.279, 500000), ("H I", 397.007, 8000), ("O I", 777.194, 870),
                       ("O I", 844.636, 1000)])
    faint_h = [(777.19, 1.0), (844.64, 0.6), (397.0, 0.05)]
    tbl = assign_peaks(find_emission_peaks(gaussian_spectrum(faint_h)), WL, nist, "O2")
    near_397 = tbl.iloc[int(np.argmin(np.abs(tbl["peak_nm"] - 397.0)))]
    assert near_397["species"] == ""                     # H-epsilon without H-alpha is not credible
    assert set(tbl.loc[tbl["species"] == "O I", "confidence"]) == {"firm"}
    with_alpha = faint_h + [(656.28, 0.2)]
    tbl = assign_peaks(find_emission_peaks(gaussian_spectrum(with_alpha)), WL, nist, "O2")
    h = tbl[tbl["species"] == "H I"]
    assert len(h) == 2 and set(h["confidence"]) == {"tentative"}   # impurity lines stay tentative
