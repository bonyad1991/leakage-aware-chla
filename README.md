# leakage-aware-chla

**Chlorophyll-a retrieval from Sentinel-2 MSI reflectance where every validation
design is audited for leakage between training and test.**

Most published Chl-a retrievals report a random-split R². Random splits put
neighbouring samples of the same site and the same day on both sides of the
split, so the reported skill partly measures memorisation, not retrieval.

This repository quantifies that gap. One single-file module runs five validation
designs that differ **only** in how they separate training from test, over six
ML learners and 27 predictors, with split-conformal prediction intervals
calibrated on components the model never saw.

---

## The leakage ladder

| Design | What it removes | What still leaks |
|---|---|---|
| Random row split | — | same site, same day, same campaign |
| **Component-blocked** | dataset-site overlap | ~18 % of test rows within 0.5° of training |
| **Spatial window (10 km)** | geographic proximity | smaller training set |
| **Coordinate-linked** | 0.5° cell sharing | residual regional dependence |
| **Leave-one-region-out** | entire regions | best available proxy for true transfer |

Every design uses the same learners and repeat count, so the difference between
rows is the effect of the design — not of the model.

The module also runs: a one-band-out ablation, a collinearity audit with VIF,
an external application to a real Sentinel-2 scene, a field match-up campaign,
a mixture-density-network benchmark for per-pixel uncertainty, SHAP on
outer-fold models, and an NDCI benchmark.

## Install

```bash
git clone https://github.com/bonyad1991/leakage-aware-chla.git
cd leakage-aware-chla
pip install -r requirements.txt
```

## Data

Download the in-situ reflectance database and the ESA spectral response
functions, then place them here:

```
data/
├── GLORIA/                                       # in-situ database download
│   ├── 1) Metadata and water quality measurements/
│   ├── 2) Remote sensing reflectance/
│   └── 3) Quality control (QC) flags/
└── S2A_spectral_response_functions.xlsx          # ESA, v4.0
```

Or point anywhere — no path is hardcoded:

```bash
export CHL_BASE=/path/to/GLORIA
export CHL_SRF=/path/to/S2A_spectral_response_functions.xlsx
```

## Run

```bash
python leakage_aware_chla.py --dry-run    # resolve and check the paths
python leakage_aware_chla.py --pilot      # smoke test, minutes
python leakage_aware_chla.py              # the full study
```

Or paste the whole file into one Jupyter cell and execute it.

## Outputs

```
outputs/
├── chla_accuracy_<run_id>.xlsx               accuracy workbook
├── chla_<name>_<run_id>.csv / .json          one table per analysis
├── chla_sensitivity_workbook_<run_id>.xlsx   one sheet per sensitivity run
├── chla_run_<run_id>.log                     full console log
├── Paper_Figures_<run_id>/                   figures + source CSV per panel
└── Reports_<run_id>/                         one Markdown report per step
```

Every figure ships a `_source.csv` beside it, so no number lives only inside a
picture.

## Optional extras

```bash
pip install -r requirements-optional.txt
```

`netCDF4` enables the real-satellite section, `torch` the mixture-density
benchmark, `shap` the outer-fold attribution. Without them each section reports
`skipped` — it never fails silently.

## Honest limits

- The cross-validation folds contain **simulated MSI bands**, not imagery: no
  atmospheric correction, BRDF, adjacency or sensor noise.
- Component blocking separates dataset-site units, **not geography**; the
  residual cell sharing is measured and attacked by two further designs.
- Macro RMSE and pooled R² answer different questions and are not
  interchangeable.
- `--pilot` numbers are never reportable.

## Citation

See `CITATION.cff`.

## Licence

MIT — see `LICENSE`.
