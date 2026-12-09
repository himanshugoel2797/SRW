---
name: Run Diff
description: Compare two simulation runs — config diffs, artifact deltas (incl. SRW intensity), and metric deltas.
---

Compare two run directories to explain **why they differ**. Adapted from diffman
(MIT). Scripts are beside this skill in `scripts/`.

## Usage

```bash
python scripts/run_diff.py A B --out report.md          # markdown report
python scripts/run_diff.py A B --json                    # machine-readable
python scripts/run_diff.py A B --delta-png delta.png     # delta heatmap
python scripts/run_diff.py A B --dataset /intensity      # HDF5 dataset diff
```

Exit code is `0` when identical, `2` when they differ — usable as a check.

## What it diffs

- `config.json` (if present on both sides) → deep structural diff (added/removed/changed paths).
- `metrics.json` (if present) → per-metric table with numeric deltas.
- Every other common file by type: `.npy`/`.h5` arrays → shape + delta stats
  (`abs_max`, `rms`, `rel_max`, `n_diff`) and a downsampled delta heatmap; SRW
  `.dat`/`.h5` intensity/wavefield → diff of the **projected intensity**; `.json`
  → structural; text → unified diff.

## Library

```python
import diff_core
diff_core.diff_configs(a, b)            # config
diff_core.array_diff(arr_a, arr_b)      # stats + delta_heatmap
diff_core.compare_dirs("runs/a", "runs/b")
diff_core.metrics_delta(ma, mb)
```

## Guidance

- Compare configs **first** — most differences are parameters, not numerics.
- Only diff artifacts produced on the **same mesh**; shape mismatch → stats only.
- Prefer metric deltas over image deltas; report `rel_max` and the tolerance.
- Diffing is not validation: a nonzero delta is expected; check it against the
  tolerance, and note that a difference does not by itself mean a regression.
