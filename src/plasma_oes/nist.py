"""NIST Atomic Spectra Database (ASD) line lists, fetched once and cached in the repo.

Kramida, A., Ralchenko, Yu., Reader, J. and NIST ASD Team, NIST Atomic Spectra
Database (version 5.x), https://physics.nist.gov/asd . Wavelengths are in air
(200-2000 nm convention of the ASD). The cached CSVs in ``reference/nist`` are
the unmodified ASD output, so the analysis runs offline and is reproducible.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import NIST_DIR

# Species that can plausibly emit in an Ar / O2 / CF4 / SF6 plasma etching Si:
# feed-gas atoms and ions, etch products (Si, S, C), and common impurities
# (H from moisture, N from air leaks, Al from chamber parts).
SPECIES = ("Ar I", "Ar II", "O I", "O II", "F I", "F II", "S I", "S II", "C I", "C II",
           "Si I", "Si II", "H I", "N I", "N II", "Al I")

ASD_URL = ("https://physics.nist.gov/cgi-bin/ASD/lines1.pl?spectra={spectra}&output_type=0"
           "&low_w={lo}&upp_w={hi}&unit=1&de=0&plot_out=0&I_scale_type=1&format=2&line_out=0"
           "&remove_js=on&en_unit=1&output=0&bibrefs=1&page_size=15&show_obs_wl=1&show_calc_wl=1"
           "&unc_out=1&order_out=0&max_low_enrg=&show_av=2&max_upp_enrg=&tsb_value=0&min_str="
           "&A_out=0&intens_out=on&max_str=&allowed_out=1&forbid_out=1&min_accur=&min_intens="
           "&conf_out=on&term_out=on&enrg_out=on&J_out=on&submit=Retrieve+Data")
USER_AGENT = "plasma-oes-analysis/1.0 (reproducible research; cached once)"


def _cache_path(species: str, cache: Path) -> Path:
    return cache / f"{species.replace(' ', '_')}.csv"


def fetch_species(species: str, lo: float = 200, hi: float = 1100, cache: Path = NIST_DIR,
                  timeout: float = 120) -> Path:
    import requests

    path = _cache_path(species, cache)
    if path.exists() and path.stat().st_size > 0:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    url = ASD_URL.format(spectra=species.replace(" ", "+"), lo=lo, hi=hi)
    r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    text = r.text
    if not text.lstrip().startswith("obs_wl") and "No lines are available" not in text:
        raise RuntimeError(f"unexpected NIST ASD reply for {species}: {text[:200]!r}")
    if not text.lstrip().startswith("obs_wl"):
        text = "obs_wl_air(nm),ritz_wl_air(nm),intens,Aki(s^-1),Acc,Ei(eV),Ek(eV)\n"
    path.write_text(text, encoding="utf-8")
    time.sleep(1.0)                                   # be gentle with the ASD server
    return path


def _clean(v) -> str:
    s = str(v) if v is not None else ""
    s = s.strip()
    if s.startswith("="):
        s = s[1:]
    return s.strip('"').strip()


def _num(s: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s.replace("[", "").replace("]", ""))
    return float(m.group(0)) if m else np.nan


def parse_asd_csv(path: Path, species: str) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw = raw.loc[:, [c for c in raw.columns if not c.startswith("Unnamed")]]
    cols = {c: raw[c].map(_clean) for c in raw.columns}
    obs = cols.get("obs_wl_air(nm)", pd.Series(dtype=str)).map(_num)
    ritz = cols.get("ritz_wl_air(nm)", pd.Series(dtype=str)).map(_num)
    df = pd.DataFrame({
        "species": species,
        "wavelength_nm": obs.fillna(ritz),
        "rel_intensity": cols.get("intens", pd.Series([""] * len(raw))).map(_num),
        "intensity_flags": cols.get("intens", pd.Series([""] * len(raw))).str.replace(r"[\d.]", "", regex=True),
        "Aki_s-1": cols.get("Aki(s^-1)", pd.Series([""] * len(raw))).map(_num),
        "Ei_eV": cols.get("Ei(eV)", pd.Series([""] * len(raw))).map(_num),
        "Ek_eV": cols.get("Ek(eV)", pd.Series([""] * len(raw))).map(_num),
        "lower": (cols.get("conf_i", "") + " " + cols.get("term_i", "")).str.strip() if "conf_i" in cols else "",
        "upper": (cols.get("conf_k", "") + " " + cols.get("term_k", "")).str.strip() if "conf_k" in cols else "",
    })
    return df.dropna(subset=["wavelength_nm"]).reset_index(drop=True)


def load_lines(species=SPECIES, cache: Path = NIST_DIR, fetch: bool = True) -> pd.DataFrame:
    """All cached lines for ``species`` (fetching any that are missing when online)."""
    frames = []
    for sp in species:
        path = _cache_path(sp, cache)
        if not path.exists():
            if not fetch:
                continue
            path = fetch_species(sp, cache=cache)
        frames.append(parse_asd_csv(path, sp))
    lines = pd.concat(frames, ignore_index=True)
    lines["element"] = lines["species"].str.split().str[0]
    lines["ion"] = lines["species"].str.split().str[1]
    return lines.sort_values("wavelength_nm").reset_index(drop=True)
