"""Diff engine for comparing two run directories.

Adapted from diffman (MIT) — https://github.com/himanshugoel2797/diffman
Original: src/diffman/server.py (diff_configs, _compute_artifact_diff, _array_diff)

Functions:
    diff_configs(parent, child)        -> flat list of added/removed/changed paths
    array_diff(a, b)                   -> shape + delta stats (+ downsampled delta)
    file_diff(path_a, path_b)          -> type-dispatched diff (npy/h5/json/srw/text)
    compare_dirs(a, b)                 -> per-file entries for two run dirs
    metrics_delta(a, b)                -> per-metric delta rows
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from pathlib import Path

import numpy as np

# Make the sibling srw-analysis loaders importable (optional).
_SRW_SCRIPTS = Path(__file__).resolve().parents[2] / "srw-analysis" / "scripts"
if _SRW_SCRIPTS.is_dir() and str(_SRW_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SRW_SCRIPTS))

IGNORE = {".git", "__pycache__", ".research", ".srw-research", ".pytest_cache"}


def diff_configs(parent: dict, child: dict, path: str = "") -> list[dict]:
    """Deep diff two config dicts -> [{path, kind, parent, child}]."""
    out: list[dict] = []
    pk = set(parent.keys()) if isinstance(parent, dict) else set()
    ck = set(child.keys()) if isinstance(child, dict) else set()
    for k in sorted(pk | ck):
        p = path + ("." if path else "") + str(k)
        in_p, in_c = k in pk, k in ck
        if in_p and not in_c:
            out.append({"path": p, "kind": "removed", "parent": parent[k], "child": None})
        elif in_c and not in_p:
            out.append({"path": p, "kind": "added", "parent": None, "child": child[k]})
        else:
            pv, cv = parent[k], child[k]
            if isinstance(pv, dict) and isinstance(cv, dict):
                out.extend(diff_configs(pv, cv, p))
            elif pv != cv:
                out.append({"path": p, "kind": "changed", "parent": pv, "child": cv})
    return out


def _downsample(a, target_max: int):
    a = np.asarray(a)
    if a.ndim != 2:
        return a
    ny, nx = a.shape
    sy = max(1, int(np.ceil(ny / target_max)))
    sx = max(1, int(np.ceil(nx / target_max)))
    return a[::sy, ::sx]


def array_diff(a, b, target_max: int = 256) -> dict:
    """Shape + element-wise stats of (b - a); downsampled delta for 2D."""
    a, b = np.asarray(a), np.asarray(b)
    meta = {"kind": "array_diff", "shape_a": list(a.shape), "shape_b": list(b.shape),
            "dtype_a": str(a.dtype), "dtype_b": str(b.dtype)}
    if a.shape != b.shape:
        meta["note"] = "shapes differ; element-wise diff not computed"
        return meta
    d = b.astype(float) - a.astype(float)
    absd = np.abs(d)
    finite = np.isfinite(d)
    if finite.any():
        denom = np.maximum(np.abs(a.astype(float)), np.abs(b.astype(float)))
        rel = np.zeros_like(d, dtype=float)
        mask = denom > 0
        rel[mask] = absd[mask] / denom[mask]
        meta["stats"] = {
            "min": float(d[finite].min()), "max": float(d[finite].max()),
            "mean": float(d[finite].mean()), "abs_max": float(absd[finite].max()),
            "abs_mean": float(absd[finite].mean()),
            "rms": float(np.sqrt((d[finite] ** 2).mean())),
            "rel_max": float(rel[finite].max()),
            "n_diff": int((absd > 0).sum()), "n_total": int(d.size),
        }
    else:
        meta["stats"] = None
        meta["note"] = "all-non-finite delta"
    if d.ndim == 2:
        meta["delta_heatmap"] = _downsample(d, target_max).tolist()
    elif d.ndim == 1:
        stride = max(1, d.size // target_max)
        meta["delta_series"] = d[::stride].tolist()
    return meta


def file_diff(path_a: str, path_b: str, *, dataset: str | None = None,
              target_max: int = 256) -> dict:
    """Type-dispatched diff. Refuses cross-extension comparisons."""
    ext = os.path.splitext(path_a)[1].lower()
    if os.path.splitext(path_b)[1].lower() != ext:
        return {"kind": "error", "note": "extensions differ; refusing to compare"}

    # SRW intensity/wavefield: compare projected intensity.
    try:
        import srw_io

        if srw_io.is_srw_file(path_a) and srw_io.is_srw_file(path_b):
            la, lb = srw_io.load(path_a), srw_io.load(path_b)
            if "error" not in la and "error" not in lb:
                out = array_diff(srw_io.project(la, "intensity")["data"],
                                 srw_io.project(lb, "intensity")["data"], target_max)
                out["kind"] = "srw_intensity_diff"
                return out
    except Exception:
        pass

    if ext == ".npy":
        return array_diff(np.load(path_a, allow_pickle=False),
                          np.load(path_b, allow_pickle=False), target_max)
    if ext in (".h5", ".hdf5"):
        if not dataset:
            return {"kind": "error", "note": "h5 diff requires dataset=<path>"}
        import h5py

        with h5py.File(path_a, "r") as fa, h5py.File(path_b, "r") as fb:
            if dataset not in fa or dataset not in fb:
                return {"kind": "error", "note": f"dataset {dataset!r} missing"}
            return array_diff(fa[dataset][...], fb[dataset][...], target_max)
    if ext == ".json":
        ja = json.loads(Path(path_a).read_text())
        jb = json.loads(Path(path_b).read_text())
        if isinstance(ja, dict) and isinstance(jb, dict):
            return {"kind": "json_diff", "entries": diff_configs(ja, jb)}
        return {"kind": "json_diff", "equal": ja == jb}
    try:
        ta = Path(path_a).read_text().splitlines(keepends=True)
        tb = Path(path_b).read_text().splitlines(keepends=True)
    except UnicodeDecodeError:
        return {"kind": "error", "note": f"binary file with no handler for {ext!r}"}
    return {"kind": "text_diff", "diff": "".join(difflib.unified_diff(
        ta, tb, fromfile=os.path.basename(path_a), tofile=os.path.basename(path_b), n=3))}


def compare_dirs(a: str, b: str, *, ignore: set[str] = IGNORE,
                 dataset: str | None = None, target_max: int = 256,
                 max_files: int = 300) -> list[dict]:
    """Compare two run directories file-by-file (added/removed/common)."""
    A, B = Path(a), Path(b)
    rels: set[str] = set()
    for root in (A, B):
        for p in root.rglob("*"):
            if p.is_file() and not any(part in ignore for part in p.parts):
                rels.add(str(p.relative_to(root)))
    entries: list[dict] = []
    for rel in sorted(rels)[:max_files]:
        pa, pb = A / rel, B / rel
        if pa.exists() and not pb.exists():
            entries.append({"rel": rel, "kind": "removed"})
        elif pb.exists() and not pa.exists():
            entries.append({"rel": rel, "kind": "added"})
        else:
            entries.append({"rel": rel, "kind": "common",
                            "diff": file_diff(str(pa), str(pb), dataset=dataset,
                                              target_max=target_max)})
    return entries


def metrics_delta(a: dict, b: dict) -> list[dict]:
    """Per-metric rows with numeric deltas where both sides are numeric."""
    rows = []
    for k in sorted(set(a) | set(b)):
        av, bv = a.get(k), b.get(k)
        row = {"metric": k, "a": av, "b": bv}
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            row["delta"] = bv - av
        elif av != bv:
            row["changed"] = True
        rows.append(row)
    return rows
