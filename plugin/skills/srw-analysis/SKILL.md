---
name: SRW Analysis
description: Load, visualize, and measure SRW intensity/wavefield outputs (spot metrics, cuts, representations).
---

Tools for analyzing SRW output files (intensity `.dat`/`.h5`, wavefield `.h5`).
Scripts are beside this skill in `scripts/`. Adapted from diffman (MIT).

Requires `numpy` (+ `matplotlib` for figures, `h5py` for HDF5); SRW's own readers
(`srwpy`) are used when present and the loader degrades gracefully without it.

## Load & project

```python
import sys; sys.path.insert(0, "<skill>/scripts")
import srw_io
assert srw_io.is_srw_file(path)          # content sniff
loaded = srw_io.load(path)               # {'kind','mesh','data'|'fields',...}
proj = srw_io.project(loaded, "intensity")   # repr: intensity|amplitude|phase|real|imag
data = proj["data"]                      # 2D array
cuts = srw_io.cuts(data)                 # {'h': row cut, 'v': col cut}
small, stride = srw_io.downsample(data, 512)
```

Use `srw_io.load`'s `srwl_uti_read_*` path so files written by `srwl_uti_save_*`
round-trip. For wavefields, `project` sums over energy (or a chosen slice) and
selects polarization.

## Measure

```python
import srw_metrics
srw_metrics.stats(data, mesh=proj["mesh"])   # total, peak, centroid, RMS, FWHM
```

Sizes are in mesh units when a mesh is supplied, else pixels. Report units.

## Figure

```bash
python scripts/analyze.py FILE --repr intensity --out fig.png
```
Prints JSON stats and writes a heatmap + center cuts.

## Guidance

- Analyze the **downsampled** array for display; compute metrics on the full array.
- State the representation and polarization; phase is wrapped (−π, π].
- When comparing runs, use the same mesh and repr, and diff the metrics, not the
  images alone.
- Save figures next to the run; keep the producing command for provenance.
