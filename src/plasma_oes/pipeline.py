"""Stage functions called by ``run_all.py``. Each stage skips work whose outputs exist."""
from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .config import DataPaths, data_paths


@dataclass
class Context:
    mode: str                         # "full" | "sample" | "synthetic"
    paths: DataPaths
    out_dir: Path
    sample_fraction: float | None = None
    workers: int | None = None
    connections: int = 8
    max_steps: int | None = None
    seed: int = 0
    timings: dict = field(default_factory=dict)

    @classmethod
    def from_args(cls, args, repo_root: Path) -> "Context":
        base = data_paths(args.data_dir)
        if args.synthetic:
            mode, root = "synthetic", base.root / "synthetic"
        elif args.sample is not None:
            if not 0 < args.sample <= 1:
                raise SystemExit("--sample must be in (0, 1]")
            mode, root = "sample", base.root / "sample"
        else:
            mode, root = "full", base.root
        paths = DataPaths(root).ensure()
        out = Path(args.out_dir) if args.out_dir else (repo_root if mode == "full" else root / "outputs")
        max_steps = args.max_steps if args.max_steps is not None else (None if mode == "synthetic" else 10000)
        return cls(mode, paths, out.resolve(), args.sample, args.workers, args.connections, max_steps, args.seed)

    # output folders -------------------------------------------------------
    @property
    def results(self) -> Path:
        p = self.out_dir / "results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def figures(self) -> Path:
        p = self.out_dir / "figures"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def docs(self) -> Path:
        p = self.out_dir / "docs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.paths.root / "pipeline.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def run_info(self) -> dict:
        import numpy, pandas, scipy, sklearn, matplotlib  # noqa: E401
        return {
            "package_version": __version__, "mode": self.mode, "sample_fraction": self.sample_fraction,
            "max_steps": self.max_steps, "seed": self.seed, "python": sys.version.split()[0],
            "platform": platform.platform(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "finished": time.strftime("%Y-%m-%d %H:%M"),
        }


# ------------------------------------------------------------------ stages --
def _parts(ctx: Context) -> list[Path]:
    from .download import load_manifest

    if ctx.mode == "synthetic":
        manifest = json.loads((ctx.paths.raw / "manifest.json").read_text())
    else:
        manifest = load_manifest()
    return [ctx.paths.raw / f["key"] for f in sorted(manifest["files"], key=lambda f: f["key"])]


def stage_download(ctx: Context, force: bool = False) -> None:
    from .download import DownloadError, download_parts, load_manifest, md5_file

    if ctx.mode == "sample":
        ctx.log("[download] sample mode: blocks are fetched during extraction")
        return
    if ctx.mode == "synthetic":
        from .synthetic import make_archive

        manifest_path = ctx.paths.raw / "manifest.json"
        if force or not manifest_path.exists():
            make_archive(ctx.paths.raw, seed=ctx.seed, log=ctx.log)
        manifest = json.loads(manifest_path.read_text())
        for f in manifest["files"]:                     # same md5 gate as the real download
            if md5_file(ctx.paths.raw / f["key"]) != f["md5"]:
                raise DownloadError(f"synthetic part {f['key']} failed its md5 check")
        ctx.log(f"[download] synthetic archive ready ({len(manifest['files'])} parts, md5 verified)")
        return
    download_parts(load_manifest(), ctx.paths.raw, connections=ctx.connections, log=ctx.log)


def stage_extract(ctx: Context, force: bool = False) -> None:
    from .extract import extract_archive, extract_logs, select_sample_blocks
    from .xzblocks import LocalParts, RemoteParts, read_layout

    out = ctx.paths.extracted
    if not force and (out / "extract_summary.json").exists() and (out / "frames.npz").exists():
        ctx.log("[extract] already done: " + (out / "extract_summary.json").read_text().replace("\n", " "))
        return
    cache = None
    blocks = None
    if ctx.mode == "sample":
        from .download import load_manifest

        files = sorted(load_manifest()["files"], key=lambda f: f["key"])
        source = RemoteParts([f["url"] for f in files], [f["size"] for f in files])
        layout = read_layout(source)
        blocks = select_sample_blocks(layout, ctx.sample_fraction, ctx.seed)
        cache = ctx.paths.blocks
        ctx.log(f"[extract] sample mode: {len(blocks)} of {len(layout.blocks)} blocks "
                f"(~{sum(layout.blocks[b].padded_size for b in blocks) / 1e9:.1f} GB)")
    else:
        source = LocalParts(_parts(ctx))
        layout = read_layout(source)
    extract_logs(source, layout, out, cache_dir=cache, log=ctx.log)
    extract_archive(source, layout, out, blocks=blocks, workers=ctx.workers, cache_dir=cache, log=ctx.log)


def stage_dataset(ctx: Context, force: bool = False) -> None:
    from .dataset import build_tables

    build_tables(ctx.paths, force=force, log=ctx.log)


def stage_lines(ctx: Context, force: bool = False) -> None:
    from .lines import run_line_analysis

    run_line_analysis(ctx, force=force)


def stage_pca(ctx: Context, force: bool = False) -> None:
    from .pca import run_pca

    run_pca(ctx, force=force)


def stage_predict(ctx: Context, force: bool = False) -> None:
    from .predict import run_prediction

    run_prediction(ctx, force=force)


def stage_figures(ctx: Context, force: bool = False) -> None:
    from .figures import make_all_figures

    make_all_figures(ctx)


def stage_explorer(ctx: Context, force: bool = False) -> None:
    from .explorer import build_explorer

    build_explorer(ctx)
