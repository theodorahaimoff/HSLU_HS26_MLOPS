# Swiss Segmented Unemployment Rate Predictor

**Live app:** [unemployment-nowcast](https://unemployment-nowcast-qys6j7a5oq-oa.a.run.app) · **Video pitch (3 min):** _link follows_

MLOps HS26 semester project (P04) — Hochschule Luzern

[![CI](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/ci.yml/badge.svg)](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/ci.yml)
[![Feature pipeline](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/feature_pipeline.yml/badge.svg)](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/feature_pipeline.yml)
[![Training pipeline](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/training_pipeline.yml/badge.svg)](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/training_pipeline.yml)
[![Deploy](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/deploy.yml/badge.svg)](https://github.com/theodorahaimoff/HSLU_HS26_MLOPS/actions/workflows/deploy.yml)

An **estimate of a quarter not yet published** (a nowcast) of Switzerland's ILO unemployment rate: the national
total and 44 demographic segments (gender × nationality × age group), 45 series in total. The latest official
release (SAKE, quarterly) is the base; between releases the estimate is refreshed from weekly and monthly economic
indicators, so it tracks the most current information rather than providing a future outlook.

[Proposal (MS1)](docs/proposal.pdf) · [Decision log](docs/decisions.md) · [MS2 summary](docs/ms2_summary.pdf) · [MS3 summary](docs/ms3_summary.pdf) · [MS4 summary](docs/ms4_summary.pdf)

## Status

| Milestone | State |
|---|---|
| MS1 · Proposal | ✅ submitted, reviews answered in [`docs/ms2_summary.pdf`](docs/ms2_summary.pdf) |
| **MS2 · Feature pipeline** | ✅ live ingestion + backfill, leakage-checked features in a versioned feature store on GCS, scheduled daily |
| **MS3 · Training pipeline** | ✅ pooled LightGBM, walk-forward backtest, auto-retrain on new SAKE release — [W&B project](https://wandb.ai/theodora-haimoff-hochschule-luzern/hslu-mlops-hs26) · [Registry](https://wandb.ai/registry/model) · [`docs/ms3_summary.pdf`](docs/ms3_summary.pdf) |
| **MS4 · Live system** | daily batch forecasts for all 45 segments, monitoring, Streamlit app on Cloud Run |

**Where to look first (MS4):**
[`src/inference_pipeline/predict.py`](src/inference_pipeline/predict.py) champion + newest features → 45 forecasts ·
[`src/training_pipeline/promotion.py`](src/training_pipeline/promotion.py) the gate for a new champion ·
[`src/inference_pipeline/monitor.py`](src/inference_pipeline/monitor.py) drift, stability, realised error ·
[`.github/workflows/feature_pipeline.yml`](.github/workflows/feature_pipeline.yml) the daily chain ·
[`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) candidate, smoke test, switch ·
[`docs/decisions.md`](docs/decisions.md) D20–D24.

## Architecture (FTI)

```mermaid
flowchart LR
    SAKE[("BFS SAKE<br/><sub>quarterly · target</sub>")] --> Feat
    WEA[("SECO WEA<br/><sub>weekly</sub>")] --> Feat
    LIK[("SNB / BFS LIK<br/><sub>monthly</sub>")] --> Feat
    Feat["Feature pipeline<br/><sub>daily · GitHub Actions</sub>"] -->|raw pulls + features| FS[("GCS bucket<br/><sub>versioned Parquet</sub>")]
    FS -->|read| Train["Training pipeline<br/><sub>on new SAKE release</sub>"]
    Train -->|register| Reg[("W&B registry")]
    Reg -->|champion| Inf["Inference pipeline<br/><sub>daily batch, 45 segments</sub>"]
    FS -->|newest features| Inf
    Inf -->|forecasts| FC[("GCS bucket<br/><sub>forecasts, drift reports</sub>")]
    FC --> UI["Streamlit app<br/><sub>Cloud Run</sub>"]
```

| Pipeline | Input → output | Trigger |
|---|---|---|
| **Feature** | SAKE, WEA, LIK → raw pulls, features and labels in the feature store | Daily schedule + manual |
| **Training** | Features and labels → model in the registry, champion if it passes the gate (D21) | No model trained on the current SAKE release yet (D22) |
| **Inference** | Newest features + champion → 45 forecasts and a drift report on GCS (D13, D23) | After every feature run |

## Data

| Source | Role | Frequency | Access |
|--------|------|-----------|--------|
| BFS Labour Force Survey (SAKE): ILO unemployment rate by gender, nationality and age group | Target (label) and own history | Quarterly | opendata.swiss CKAN API, CSV resource |
| SECO Weekly Economic Activity (WEA), series `seco_wwa` | Nowcast feature | Weekly | CSV from SECO, no key |
| BFS consumer price index (LIK), year-on-year inflation `VVP` | Nowcast feature | Monthly | SNB data portal, cube `plkopr`, CSV, no key |

**Scope.** SAKE from 2010Q1, the first quarter with the full gender × nationality × age breakdown. The 65+ age group
is excluded. This gives the national total plus 44 segments, with no missing values.

**How it stays live.** SAKE changes once a quarter, so the estimate is a nowcast — an estimate of the current
quarter's rate before the official figure is published, not an outlook for a future period. New WEA values arrive
weekly and new LIK values monthly, and each refreshes the features. A new SAKE release triggers retraining (D1, D4).
The refresh keeps the estimate current, but in the backtest it did not make it more accurate during a quarter (D20).

**Target.** The year-on-year change of the rate in the target quarter; the forecast is the same quarter last year
plus the predicted change, because SAKE is not seasonally adjusted (D6). Success target: at least 15 % lower MAE than
the seasonal-naive baseline on the 28 reliable segments, i.e. at most 0.535 pp (D10).

**Model.** The mean of two pooled LightGBM models, one with and one without WEA and inflation (D20). Walk-forward
backtest, MAE in pp on the 28 reliable segments, snapshot of 2026-10-15:

| Model | 2023Q3–2026Q2 | 2020Q4–2023Q3 |
|---|---|---|
| **Average (served)** | **0.498** | **0.665** |
| With WEA and inflation | 0.543 | 0.634 |
| Without WEA and inflation | 0.478 | 0.726 |
| Seasonal naive | 0.630 | 0.952 |
| Persistence | 0.672 | 0.727 |

**Change from the MS1 proposal.** The proposal used SAKE with a quarterly CPI covariate only. After the MS1 reviews
(editorial point E1) WEA was added and CPI switched to monthly LIK. See [`docs/decisions.md`](docs/decisions.md).

## Feature store

A "versioned Parquet on GCS" feature store, in one bucket:

```
raw/pull_log.csv                                     every pull: download date, SHA-256, release date, file
raw/<sake|wea|lik>/<download time>.csv               the raw file, stored only when its content changed
feature_store/features/version=<run time>/
    features.parquet                                 one row per segment and as-of date, features + labels
    manifest.json                                    source hashes, git commit, lags, columns
training/last_trained.json                           SAKE file the newest model was trained on (D22)
forecasts/run=<time>/forecasts.parquet               one file per inference run, with model and feature version
forecasts/history.parquet                            all runs in one table, read by the app
monitoring/run=<time>/report.json                    drift, stability and realised error of the run
monitoring/history.parquet                           one row per report
```

Each run recomputes the full **backfill** (one row set per SAKE release since 2011Q1, plus one per calendar-month end
between consecutive releases, the training data) and adds **refresh** rows as of the run date (the newest nowcast).
Every row is computed only from values that were published by its `as_of` date (point-in-time correct, D7).
Before anything is written, every pull is validated (structure and plausible value ranges, D14) and the features are
checked for leakage; the run stops if a check fails.

Versions use UTC run timestamps (`2026-12-02T171530Z`) so a second run on the same day keeps the first (A1).
`features.parquet` is written first; a version is only visible to readers once its `manifest.json` exists.

| Group | Columns |
|---|---|
| Keys | `as_of`, `kind` (release / month_end / refresh), `segment`, `quarter_t`, `target_quarter` |
| Segment | `gender`, `nationality`, `age_group`, `target_qoy` |
| Own history | `rate_t`, `rate_t1`, `rate_t3`, `yoy_t`, `status_t` (BFS reliability code) |
| WEA | `wea_13w`, `wea_q1` … `wea_q4` |
| Inflation | `lik_latest`, `lik_q1` … `lik_q4` |
| Audit | `wea_last_week`, `lik_last_month`, `sake_released`, `days_since_release` |
| Labels | `y_rate`, `y_yoy` (empty for the quarter still to forecast) |

Read it with `src.common.feature_store.load_features(store, version=None)`, the latest version by default.

## Run it

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 and all packages come from `uv.lock`.

```bash
git clone https://github.com/theodorahaimoff/HSLU_HS26_MLOPS.git
cd HSLU_HS26_MLOPS
uv sync --locked                     # exact versions from uv.lock: feature pipeline + dev tools
uv run pytest                        # unit tests, offline, a few seconds
uv run ruff check                    # lint
```

Without any credentials, the whole system runs on the snapshots in `tests/fixtures/`. Everything is written to `data/`:

```bash
uv sync --locked --all-groups                                # adds LightGBM, W&B and Streamlit (D8)
uv run python -m src.feature_pipeline.run --offline          # 1 · features
uv run python -m src.training_pipeline.train --offline       # 2 · compare the models, backtest, train
uv run python -m src.inference_pipeline.predict --offline    # 3 · 45 forecasts
uv run python -m src.inference_pipeline.monitor --offline    #     drift and stability
uv run streamlit run streamlit_app.py                        # 4 · app on http://localhost:8501
```

**With the live sources**, leave out `--offline`. Copy `.env.example` to `.env`, fill in `GCS_BUCKET` and
`WANDB_API_KEY`, and log in once with `gcloud auth application-default login`. More commands:

```bash
uv run python -m src.training_pipeline.baselines             # MAE of the two naive baselines
uv run python -m src.training_pipeline.wea_revision          # effect of a WEA revision on the forecast
```

Settings of the training are in [`config/training.toml`](config/training.toml) and are logged with every run.

**Docker**: three images from one Dockerfile, non-root, without credentials.

```bash
docker build -t unemployment-features .                      # feature pipeline
docker build -t unemployment-model --target model .          # training and inference pipeline
docker build -t unemployment-ui --target ui .                # app
docker run --rm unemployment-features --offline
docker run --rm -p 8080:8080 unemployment-ui                 # empty until GCS_BUCKET and credentials are passed in
```

## Automation

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Every push and pull request | Lint, unit tests, all pipelines offline, three Docker images |
| [`feature_pipeline.yml`](.github/workflows/feature_pipeline.yml) | Daily 05:17 UTC + manual | The chain: features → training if due → inference and monitoring. Opens an issue if a job fails |
| [`training_pipeline.yml`](.github/workflows/training_pipeline.yml) | Called by the chain + manual | Compare, backtest, log to W&B, promote |
| [`inference_pipeline.yml`](.github/workflows/inference_pipeline.yml) | Called by the chain + manual | Forecasts and drift report. Opens an issue on drift |
| [`deploy.yml`](.github/workflows/deploy.yml) | Every push to `main` | App to Cloud Run: candidate without traffic, smoke test, switch |

`force_train` under *Run workflow* runs the whole chain without a new SAKE release.

GitHub logs in to Google Cloud without a key (D24, one-time setup in [`scripts/setup_gcp.sh`](scripts/setup_gcp.sh)).
The secrets `GCS_BUCKET` and `WANDB_API_KEY` are GitHub repository secrets, never in the repository.

**Roll back**

```bash
# Bad app version: all traffic back to the previous revision
gcloud run revisions list --service unemployment-nowcast --region europe-west6
gcloud run services update-traffic unemployment-nowcast --region europe-west6 --to-revisions <revision>=100
# Bad model: move the alias "champion" back to the older version in the W&B registry, then forecast again
gh workflow run inference_pipeline.yml
```

## Repository layout

```
.github/workflows/      ci, feature_pipeline (daily chain), training_pipeline, inference_pipeline, deploy
config/training.toml    settings of the training pipeline
docs/                   proposal, milestone summaries, decisions.md
notebooks/              01 data exploration, 02 features, 03 training (MS3), 04 model choice and inference
scripts/setup_gcp.sh    one-time Google Cloud setup
src/
├── common/             config, storage (GCS / local), feature store, forecast store, model, registry
├── feature_pipeline/   sources (pull, parse, validate), pull_log, features (build, backfill, checks), run
├── training_pipeline/  config, baselines, train (compare, backtest, fit), promotion (gate), wea_revision (A1)
└── inference_pipeline/ predict, monitor, smoke_test
streamlit_app.py        the app
tests/                  unit tests, no network or credentials needed
Dockerfile · .dockerignore · pyproject.toml · uv.lock · .env.example
```
