"""Compare two run directories: config diff, artifact diff, metric deltas.

Adapted from diffman (MIT) — https://github.com/himanshugoel2797/diffman

Usage:
    python run_diff.py A B [--dataset PATH] [--out report.md] [--json]
                            [--delta-png out.png] [--target-max 256]

Exit code is 0 when the runs are identical, 2 when they differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import diff_core


def _load_json(path: Path):
    try:
        return json.loads(path.read_text()) if path.is_file() else None
    except json.JSONDecodeError:
        return None


def _markdown(a: str, b: str, entries, config_diff, metrics) -> str:
    lines = [f"# Run diff", "", f"- a: `{a}`", f"- b: `{b}`", ""]
    if config_diff is not None:
        lines.append("## Config diff")
        lines += [f"- {e['kind']}: `{e['path']}`  {e['parent']!r} -> {e['child']!r}"
                  for e in config_diff] or ["(no differences)"]
        lines.append("")
    if metrics is not None:
        lines += ["## Metrics", "| metric | a | b | delta |", "|---|---|---|---|"]
        for r in metrics:
            d = f"{r['delta']:+.6g}" if "delta" in r else ("changed" if r.get("changed") else "")
            lines.append(f"| {r['metric']} | {r['a']} | {r['b']} | {d} |")
        lines.append("")
    lines.append("## Files")
    for e in entries:
        if e["kind"] != "common":
            lines.append(f"- {e['kind']}: `{e['rel']}`")
            continue
        d = e["diff"]
        k = d.get("kind")
        if k in ("array_diff", "srw_intensity_diff") and d.get("stats"):
            s = d["stats"]
            lines.append(f"- diff: `{e['rel']}`  d_abs_max={s['abs_max']:.4g} "
                         f"d_rms={s['rms']:.4g} rel_max={s['rel_max']:.3g}")
        elif k == "json_diff":
            lines.append(f"- json: `{e['rel']}`  ({len(d.get('entries', []))} changes)")
        elif k == "text_diff":
            lines.append(f"- text: `{e['rel']}`")
        elif k == "error":
            lines.append(f"- error: `{e['rel']}`  {d.get('note')}")
        else:
            lines.append(f"- common: `{e['rel']}`")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--dataset", help="HDF5 dataset to diff")
    ap.add_argument("--out", help="write a markdown report here")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of markdown")
    ap.add_argument("--delta-png", help="save a delta heatmap of the first 2D array diff")
    ap.add_argument("--target-max", type=int, default=256)
    args = ap.parse_args(argv)

    A, B = Path(args.a), Path(args.b)
    config_diff = None
    ca, cb = _load_json(A / "config.json"), _load_json(B / "config.json")
    if isinstance(ca, dict) and isinstance(cb, dict):
        config_diff = diff_core.diff_configs(ca, cb)
    metrics = None
    ma, mb = _load_json(A / "metrics.json"), _load_json(B / "metrics.json")
    if isinstance(ma, dict) and isinstance(mb, dict):
        metrics = diff_core.metrics_delta(ma, mb)

    entries = diff_core.compare_dirs(str(A), str(B), dataset=args.dataset,
                                     target_max=args.target_max)
    changed = bool(config_diff) or any(
        e["kind"] != "common" or (e.get("diff", {}).get("kind") in
                                  ("array_diff", "srw_intensity_diff", "json_diff", "text_diff")
                                  and _nontrivial(e["diff"]))
        for e in entries)

    if args.json:
        payload = {"a": str(A), "b": str(B), "config_diff": config_diff,
                   "metrics": metrics, "files": entries, "changed": changed}
        print(json.dumps(payload, indent=2))
    else:
        report = _markdown(str(A), str(B), entries, config_diff, metrics)
        print(report, end="")
        if args.out:
            Path(args.out).write_text(report)
            print(f"wrote {args.out}", file=sys.stderr)

    if args.delta_png:
        for e in entries:
            d = e.get("diff", {})
            if isinstance(d, dict) and d.get("delta_heatmap"):
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(6, 5))
                im = ax.imshow(d["delta_heatmap"], origin="lower", cmap="coolwarm")
                ax.set_title(f"delta: {e['rel']}")
                fig.colorbar(im, ax=ax)
                fig.tight_layout()
                fig.savefig(args.delta_png, dpi=120)
                print(f"wrote {args.delta_png}", file=sys.stderr)
                break
    return 2 if changed else 0


def _nontrivial(d: dict) -> bool:
    k = d.get("kind")
    if k in ("array_diff", "srw_intensity_diff"):
        return bool(d.get("stats") and d["stats"].get("n_diff"))
    if k == "json_diff":
        return bool(d.get("entries")) or d.get("equal") is False
    if k == "text_diff":
        return bool(d.get("diff"))
    return k not in ("error",)


if __name__ == "__main__":
    raise SystemExit(main())
