# CTS Decoding — Code (`code/`)

This directory contains the **reference Python implementation** of *Conformal Token Set (CTS)* decoding: split conformal calibration on token-level negative log-likelihood scores, optional top‑\(k\) logit envelopes, and evaluation utilities for causal LMs (HuggingFace `transformers` + WikiText streaming).

The code is structured as an importable package **`cts`** plus CLI entrypoints and scripts suitable for **GitHub** open-source release.

---

## Layout

| Path | Role |
|------|------|
| `cts/` | Core library (config, conformal math, datasets, metrics, experiments, …) |
| `cts_decode.py` | Thin CLI wrapper (same path cited by the LaTeX appendix) |
| `generate_figures.py` | Builds all `../figures/*.png` for the paper |
| `scripts/` | Sweeps, exports, micro-benchmarks |
| `tests/` | `pytest` unit tests (no GPU required for most tests) |
| `requirements.txt` | Pinned versions for reproducible installs |
| `pyproject.toml` | Optional `pip install -e .` packaging metadata |

---

## Installation

```bash
cd code
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional editable install:
pip install -e ".[dev,figures]"
```

**Hardware:** GPU strongly recommended for `cts_decode.py` and sweeps; CPU works for tiny `--max_windows` smoke tests.

---

## Quick commands

### Reproduce the paper’s main calibration + eval

```bash
python cts_decode.py --max_windows 2000 --alpha 0.1 --top_k_budget 64 --seed 0
```

### Generate PNG figures (300 dpi)

```bash
python generate_figures.py
```

### Sweep \(\alpha\) on a fixed calibration score vector

```bash
python scripts/sweep_alphas.py --max_windows 400 --eval_each 1 --out_csv artifacts/sweep_alphas.csv
```

### Multi-seed stability

```bash
python scripts/sweep_seeds.py --seeds 0,1,2 --max_windows 512
```

### Export calibration scores to `.npz`

```bash
python scripts/export_calibration.py --max_windows 800 --out artifacts/calib_scores.npz
```

### Forward-pass micro-benchmark

```bash
python scripts/benchmark_throughput.py --batch_size 4 --seq_len 128 --n_batches 30
```

---

## Running tests

```bash
cd code
pytest
```

Use `pytest -m "not slow"` if you add slow integration tests later.

---

## Package API (selected)

- **`cts.config.CTSConfig`** — validated hyperparameters.
- **`cts.experiments.ExperimentRunner`** — materializes windows, calibrates `q_hat`, runs `evaluate_cts_on_windows`.
- **`cts.conformal.conformal_quantile`** — split conformal threshold on 1D scores.
- **`cts.scoring.collect_nll_scores_from_windows`** — batched NLL nonconformity extraction.
- **`cts.metrics.evaluate_cts_on_windows`** — coverage / mean set size / abstention.
- **`cts.analysis`** — NumPy-only statistics for offline diagnostics.

---

## Hugging Face caches

Downloads land under the usual `HF_HOME` / `TRANSFORMERS_CACHE` directories. On shared clusters, point these to a fast filesystem.

---

## License

Code is released under the **MIT** license (`../LICENSE` in the repository root).

---

## Contributing (GitHub)

1. Fork the repository and create a feature branch.
2. Run `pytest` before opening a pull request.
3. Keep public APIs backward compatible when possible, or document breaking changes in this README.

---

## Citation

Please cite the companion NeurIPS submission / arXiv entry when available; until then, cite this repository URL and commit hash.
