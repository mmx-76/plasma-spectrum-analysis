"""Paths and constants shared by every pipeline stage."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = REPO_ROOT / "reference"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
DOCS_DIR = REPO_ROOT / "docs"
MANIFEST_PATH = REFERENCE_DIR / "zenodo_7704879_manifest.json"
NIST_DIR = REFERENCE_DIR / "nist"

ZENODO_RECORD_ID = "7704879"
ZENODO_DOI = "10.5281/zenodo.7704879"
AUTHORS_REPO = "https://github.com/gregdaly/generative_modelling_for_optical_plasma_diagnostics"
PAPER_DOI = "10.1088/2632-2153/aced7f"

# ---------------------------------------------------------------- spectra ----
N_PIXELS = 3072            # spectra.npy holds the central 3072 pixels ...
DETECTOR_PIXELS = 4096     # ... of a 4096-pixel detector,
DETECTOR_OFFSET = 44       # starting at detector pixel 44 (authors' demo notebook).

# Authors' wavelength calibration points: detector pixel -> NIST air wavelength (nm).
# Source: generative_decoder_demo.ipynb in the authors' repository. They label the
# three oxygen lines "O2"; they are atomic O I lines.
CALIBRATION_POINTS = (
    (1452, 615.818, "O I"),
    (1879, 738.3980, "Ar I"),
    (1967, 763.5106, "Ar I"),
    (2016, 777.194, "O I"),
    (2137, 811.5311, "Ar I"),
    (2254, 844.636, "O I"),
    (2690, 965.7786, "Ar I"),
)

# ------------------------------------------------------------- tool logs ----
# Column order of tool.npy and of the *_tool_log_ar_o2_flour.csv files.
TOOL_COLUMNS = (
    "index", "RF2_NET", "RF1_NET", "Ar_FLOW", "O2_FLOW", "CF4_FLOW", "SF6_FLOW",
    "APC_PRESSURE", "DC_BIAS",
)

# Full-scale factors that turn the normalised log values into physical units.
# Source: the authors' demo notebook ("Real measurements conversions"); the tool
# encoder takes 0-1 for powers and pressure and 0-0.5 for gas flows, so each
# flow's factor is twice its maximum flow. RF2 is the ICP source generator and
# RF1 the table (platen bias) generator. DC bias has no published factor, so it
# stays normalised (0-1 of the logged range).
PHYSICAL = {
    # column        (new name,           factor, unit)
    "RF2_NET":      ("icp_power",        3000.0, "W"),
    "RF1_NET":      ("table_power",       600.0, "W"),
    "Ar_FLOW":      ("ar_flow",           140.0, "sccm"),
    "O2_FLOW":      ("o2_flow",           100.0, "sccm"),
    "CF4_FLOW":     ("cf4_flow",          168.0, "sccm"),
    "SF6_FLOW":     ("sf6_flow",          104.0, "sccm"),
    "APC_PRESSURE": ("pressure",          100.0, "mTorr"),
    "DC_BIAS":      ("dc_bias",             1.0, "norm."),
}

FRAMES_PER_STEP = 5        # the tool moves to a new random recipe every 5 frames
GAS_ON_THRESHOLD = 0.02    # normalised flow above which a gas counts as "on" (2 % of 2x max)
PLASMA_OFF_ICP = 0.05      # normalised ICP power below which a frame is treated as plasma-off
DC_SATURATION = 0.999      # DC_BIAS pegs at 1.0 for ~2 % of frames (sensor ceiling)

GAS_MIX_ORDER = ("Ar", "O2", "Ar/O2", "CF4/O2", "SF6/O2", "CF4/SF6/O2")


@dataclass(frozen=True)
class DataPaths:
    """Locations of everything under the (git-ignored) data directory."""

    root: Path

    @property
    def raw(self) -> Path:          # downloaded archive parts
        return self.root / "raw"

    @property
    def blocks(self) -> Path:       # individually fetched xz blocks (sample mode)
        return self.root / "raw" / "blocks"

    @property
    def extracted(self) -> Path:    # spectra + tool vectors pulled out of the archive
        return self.root / "extracted"

    @property
    def processed(self) -> Path:    # analysis-ready tables
        return self.root / "processed"

    def ensure(self) -> "DataPaths":
        for p in (self.raw, self.extracted, self.processed):
            p.mkdir(parents=True, exist_ok=True)
        return self


def data_paths(data_dir: str | os.PathLike | None = None) -> DataPaths:
    root = Path(data_dir or os.environ.get("PLASMA_OES_DATA") or REPO_ROOT / "data")
    return DataPaths(root.resolve())
