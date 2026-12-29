# Decision log

Design decisions for the Swiss Segmented Unemployment Rate Predictor (P04, MLOps HS26).
Each entry names the review label it answers, so `docs/ms2_summary.pdf` can refer to it.

| ID | Date | Decision | Answers |
|----|------|----------|---------|
| D1 | 2026-10-15 | Nowcast with weekly and monthly indicators; SAKE stays the quarterly target | E1 |
| D2 | 2026-10-15 | Add SECO Weekly Economic Activity (WEA) as the main live source | E1 |
| D3 | 2026-10-15 | Switch the CPI covariate from quarterly to monthly LIK | E1 |
| D4 | 2026-10-15 | Retrain on a new SAKE release, not on a weekly schedule | E2 |
| D5 | 2026-10-15 | Store the download date with every pull of every source | A1 |
| D6 | 2026-10-15 | Predict the year-on-year change; forecast = same quarter last year + change | B2 |
| D7 | 2026-10-15 | Features computed as of the release date of the latest SAKE quarter | E1, leakage |
| D8 | 2026-11-02 | Exact dependency versions in `uv.lock`, installed with `uv sync --locked` everywhere | B3 |
| D9 | 2026-11-02 | Keep the BFS `STATUS` code as a column; set the success target on the reliable segments | A2, B1 |
| D10 | 2026-11-02 | Seasonal naive is the stronger baseline; target restated against it | B2 |
| D11 | 2026-11-02 | Data versioning with dated raw files, hashes and manifests in the bucket, not DVC | reproducibility |
| D12 | 2026-11-02 | Feature pipeline scheduled daily instead of weekly | E1 |
| D13 | 2026-11-02 | Batch inference with a Streamlit UI; no FastAPI service | E3 |
| D14 | 2026-11-02 | Validate structure and plausible value ranges of every pull before building features | data quality |
| D15 | 2026-12-02 | `days_since_release` is an audit column only, not a model feature | B1 |
| D16 | 2026-12-02 | No hierarchical reconciliation; the app says that groups may not add up | B3 |
| D17 | 2026-12-02 | WEA publication lag from pull log: not yet, `WEA_LAG_DAYS` kept for now | E2 |
| D18 | 2026-12-29 | No vintage-aware backfill: a WEA revision moves the forecast by about 0.01 pp | E3, MS3 A1 |
| D19 | 2026-12-02 | SAKE before 2010 not fully comparable; keep 2010Q1 scope | B4 |
| D20 | 2026-12-29 | Serve the average of two models: with and without WEA and inflation | MS3 B2, B3, B4 |
| D21 | 2026-12-29 | Promotion gate: same rows, better than the naive baseline, no worse than the champion | MS3 E2 |
| D22 | 2026-12-29 | Retraining stays due until a model was trained on the current SAKE file | MS3 E1 |
| D23 | 2026-12-29 | Monitoring history on GCS; drift warns, but does not retrain | MS3 E4 |
| D24 | 2026-12-29 | Cloud Run with keyless login, candidate revision and smoke test | MS4 |

---

## D1 · Nowcast design

**Context.** SAKE (BFS Labour Force Survey) is released quarterly and adds one value per series per quarter, about 3,000 rows in total. Before MS4 the pipeline would see at most one new release, so the ingest → retrain → monitor loop could barely be shown (editorial point E1).

**Decision.** The target stays the quarter-ahead ILO unemployment rate for the national total and 44 segments. Weekly and monthly indicators are added as features, so new data reaches the feature store every week and the forecast is refreshed between SAKE releases.

**Two cadences.**

| Cadence | Trigger | What runs |
|---------|---------|-----------|
| Weekly / monthly | New WEA or LIK value | Feature pipeline, inference refresh, input drift check. The UI shows "forecast as of <date>" |
| Quarterly | New SAKE release | Feature pipeline, retraining, evaluation, registry update |

**Consequence.** True unemployment values still arrive once a quarter, so model accuracy can only be measured quarterly. Drift monitoring runs on the weekly inputs instead.

**Alternatives considered.**

| Option | Why not |
|--------|---------|
| Monthly target from SECO registered unemployment | amstat.ch has no public API, monthly figures are only published as PDF reports, and the BFS table on opendata.swiss has annual averages only. Would require scraping |
| Job-ad data from Job-Room (SECO) | No official data access, only third-party scrapers |
| Second model forecasting next week's WEA | Gives a weekly label and a full weekly loop, but doubles the modelling work. Kept as future work |

## D2 · SECO Weekly Economic Activity (WEA)

**What.** SECO's weekly index of economic activity, built from daily and weekly indicators and closely tied to GDP growth. A value of 1.0 means activity was 1 % above the same week a year earlier.

**Source.** Machine-readable CSV published by SECO, no API key: `https://scheduler.swissdatas.ch/scheduled/wwa.csv`.

**Why.** Weekly updates (about 12 before MS4), official statistic, history back to 2005-01-03, which covers the backtest from 2010.

**Handling.**
- The file holds two series. Use `structure == "seco_wwa"` only and ignore `seco_wwa_pre_covid`.
- SECO labels WEA experimental and past values can be revised. Every pull is stored with its download date (see D5), so from now on each forecast can be traced to the WEA version it used. The backfill is built from the newest file, because past versions were not stored before the pipeline started (D7, limitation).
- Observed: between the pulls of 15.10 and 25.10.2026 the 2026Q1 mean of WEA changed from −0.41 to −0.49. Revisions happen in practice, not only in theory.

**Alternatives considered.**

| Option | Why not |
|--------|---------|
| KOF Economic Barometer (monthly) | Measures the same general economic activity as WEA, and would need a second API client and schedule for little new signal |
| Monitoring Consumption Switzerland (weekly card spending) | Possible later addition, not needed for E1 |
| SNB exchange rates (daily) | Possible later addition, indirect link to unemployment |

## D3 · Monthly inflation instead of quarterly CPI

**Decision.** Keep inflation as a covariate, as in the proposal, but ingest monthly year-on-year inflation instead of a quarterly CPI value.

**Source.** SNB data portal, cube `plkopr`, CSV without API key: `https://data.snb.ch/api/cube/plkopr/data/csv/en`. It republishes the BFS consumer price index (LIK). The series `VVP` is the change vs. the same month a year earlier in %. The second line of the file holds the publication date, stored with every pull (D5).

**Why.** Monthly updates about 3 weeks after month end, history from 1921, no gaps since 2010. Keeps the proposal's covariate.

**Alternatives considered.**

| Option | Why not |
|--------|---------|
| `landesindex-der-konsumentenpreise` on opendata.swiss | Published by Kanton Zug, not the BFS |
| BFS LIK datasets per year on opendata.swiss | HTML and PDF only |
| BFS table "CPI (december 2015=100), detailed results since 1982" | Last updated February 2021, old basket, `.xls` |

**Note.** Inflation correlates with the unemployment level (−0.63 three quarters later), but hardly with its change, so part of the link is likely a shared trend. Its contribution is checked in the MS3 evaluation.

## D4 · Retraining cadence

**Decision.** Retraining is triggered by a new SAKE release (new resource or changed hash → retrain → compare with the registered model). New WEA or LIK values only refresh inference.

**Why.** Weekly retraining on unchanged quarterly labels produces identical models (editorial point E2).

## D5 · Download dates for every source

**Decision.** Each ingested file is stored with its download date, and for SAKE also its release date. New SAKE releases are found by searching the BFS datasets in CKAN for the table number `ts-x-03.03.01.03a` (or the German title) and taking the newest CSV resource of the newest match, not by watching one fixed dataset name or file URL.

**Why.** A new quarterly release may be published as a separate resource (review point A1), and WEA values can be revised (D2). Storing dates makes it clear which data version every forecast used, and lets features be built only from data available at each cutoff, so nothing from the future leaks into the backtest.

**Incident (12–21.11.2026).** The first version looked the dataset up by its fixed CKAN name. The BFS creates a new dataset for every release (the August dataset was created on the Q2 release day, 18.08) and removes the old one, so from 12.11 the lookup returned 404 and every scheduled run failed before writing anything. The search by table number replaced the fixed name. Lesson: the release-detection risk named in A1 was real, and only the resource level had been made robust, not the dataset level.

## D6 · Target: year-on-year change

**Context.** SAKE values are not seasonally adjusted: Q1 and Q3 lie about 0.3 pp above the yearly mean, Q2 and Q4 below (exploration, section 3). The quarter-to-quarter change mostly reflects the season.

**Decision.** The model predicts, per segment, the change of the rate in quarter t+1 against quarter t−3 (same quarter one year earlier). The forecast is the rate in t−3 plus the predicted change. MAE is measured on the rate.

**Why.** WEA and inflation correlate clearly with the year-on-year change (WEA −0.66 two quarters back, inflation −0.50 in the same quarter), but hardly with the quarter-to-quarter change. A prediction of zero equals the seasonal-naive baseline, so the model learns a correction to it. The latest year-on-year change is a feature, so the persistence information stays available.

## D7 · Features as of the release date

**Decision.** One feature row per segment and target quarter t+1, computed as of the release date of quarter t (historically quarter end + 49 days, from now on the CSV `issued` date). Each row stores this `as_of` date.

| Group | Features |
|-------|----------|
| Segment | Gender, nationality, age group (categorical), quarter of the target |
| Own history | Rate in t, t−1, t−3, year-on-year change in t, `STATUS` of the value in t |
| WEA | Mean of the last 13 weeks before `as_of`, quarterly means 1–4 quarters back |
| Inflation | Latest year-on-year value published before `as_of`, quarterly means 1–4 quarters back |

Between SAKE releases, the weekly and monthly refresh recomputes the WEA and inflation features as of the refresh date.

**Limitation.** Only the current version of each source is available, not past versions. If SECO, the SNB or the BFS revised older values, the backtest uses the corrected numbers. From now on every pull is stored with its date (D5).

**Open: the WEA lag.** The 24 days were set from two pulls (24 and 20 days). On 02.11.2026 the newest WEA week was 28 days old, so SECO does not always publish within 24 days. If longer delays repeat, the backfill uses some WEA weeks a few days earlier than they were available. The pull log records when each week first appeared; the lag is re-measured from it in MS3, before training.

## D8 · Pinned dependencies

**Decision.** `uv.lock` pins every package with its exact version and hash, and is committed. Every install uses `uv sync --locked`: the CI run, the scheduled pipeline and the Docker build. `--locked` fails when `uv.lock` no longer matches `pyproject.toml`, so a forgotten `uv lock` turns CI red instead of installing something else. The old `requirements.txt` with minimum versions only was removed.

**Split.** `dependencies` holds only what the feature pipeline runs on (pandas, pyarrow, requests, google-cloud-storage, python-dotenv). Everything else is in dependency groups: `dev` (Jupyter, Matplotlib, pytest, ruff), `train` (LightGBM, W&B, from MS3) and `ui` (Streamlit, from MS4). A plain `uv sync` adds `dev`; the other groups are installed on request (`uv sync --group train`). The Docker image installs with `--no-dev` and gets no group at all: 27 instead of 66 packages, half the size (305 instead of 610 MB installed), and fewer packages that can carry vulnerabilities.

## D9 · Reliability flags of small segments

**Context.** Reviewers asked how the BFS marks unreliable values in small segments (A2, B1).

**Finding.** Values carry no brackets or symbols. Reliability is a separate `STATUS` column with SDMX observation status codes: `A` normal, `U` low reliability, `O` missing (no value), `P` provisional (monthly values only). In scope (2010Q1 onwards, without 65+) there are no `O` values, but 17 of 45 segments have `U` quarters, 7 of them in more than half of all quarters (exploration notebook, section 2–3).

**Decision.**
- The code is kept: every feature row has `status_t`, the status of the latest released value, so the model and the UI can use it.
- All 45 segments stay in the model and the UI. The UI (MS4) shows a "low reliability" note next to segments whose latest value is `U`.
- The success target (D10) is measured on the 28 segments without any `U` value. The 17 segments with `U` values are reported separately.

## D10 · Baseline for the success target

**Context.** The proposal set a 15 % target against the seasonal-naive baseline only (B2).

**Comparison.** Both naive baselines on the stored features, forecasts as of each release date, MAE in percentage points (`uv run python -m src.training_pipeline.baselines`):

| Segments | Seasonal naive (rate in t−3) | Persistence (rate in t) |
|---|---|---|
| 28 segments without `U` | **0.630** | 0.672 |
| 10 segments with some `U` | **0.919** | 1.348 |
| 7 segments mostly `U` | **1.272** | 1.663 |
| All 45 segments | **0.794** | 0.976 |
| National total only | 0.347 | **0.333** |

Window: the last 12 target quarters, 2023Q3–2026Q2, the same window as the walk-forward backtest in the proposal. Over all quarters since 2011Q2 the seasonal naive is better in every group, the national total included (0.377 vs 0.448).

**Decision.** Seasonal naive is the stronger baseline. Because the series is not seasonally adjusted (D6), persistence carries last quarter's season into the next one. The target is restated: **the model's MAE over the last 12 quarters is at least 15 % lower than the seasonal-naive MAE on the 28 segments without `U` values, i.e. at most 0.535 pp (0.630 × 0.85).** The 17 segments with `U` values and the national total are reported against both baselines, without a target.

**Note.** A model that predicts a year-on-year change of zero (D6) reproduces the seasonal naive exactly, so the target measures what the WEA and inflation features add on top of it. The numbers are recomputed with every new SAKE release.

## D11 · Data versioning without DVC

**Context.** The course uses DVC for data versioning: data in a remote, a pointer file with a hash in Git.

**Decision.** The same guarantees are covered without DVC, in the bucket that also holds the feature store:

| DVC | Here |
|---|---|
| Content hash in a `.dvc` file in Git | SHA-256 of every pull in `raw/pull_log.csv` |
| Data in a remote (S3, GCS) | Every changed file as `raw/<source>/<download date>.csv` on GCS |
| `git checkout` + `dvc checkout` to get a past version | Every feature version has a `manifest.json` with the hashes of its source files and the git commit of the code that built it |

**Why.** The data is not edited by hand and not committed by people: it arrives from three live sources on a schedule. The pipeline therefore versions it itself, at the moment of download, with no extra tool or second remote. DVC would add value if raw data were changed manually or if expensive pipeline stages needed caching. Neither applies: a full run takes under a minute.

## D12 · Daily schedule

**Decision.** The feature pipeline runs daily (GitHub Actions, 05:17 UTC) instead of weekly.

**Why.** WEA is published weekly and LIK monthly, but not on fixed weekdays, so a weekly run can be up to six days late. Unchanged files are not stored again (D5), so a run without new data costs a few seconds and one small feature version. GitHub can start scheduled runs hours late; the daily schedule makes up for skipped or late runs.

## D13 · Serving: batch forecasts and one Streamlit app

**Context.** The proposal planned a FastAPI backend next to a Streamlit frontend. Reviewers asked why both are needed (E3).

**Decision.** No FastAPI service. A scheduled batch inference job loads the champion model, forecasts all 45 segments and writes the forecasts to GCS. A single Streamlit app on Cloud Run reads and shows them.

**Why.** The inputs of every forecast are known before anyone asks: the features of all 45 segments are already in the feature store, and choosing a segment in the UI adds no new input. An API would only return what the batch job has already computed, as a second service to deploy, secure and monitor. This is the batch shape of the inference pipeline (SW06: scheduled batch → table, UI reads the table).

**What replaces the API's guarantees.**

| With an API | Here |
|---|---|
| `/health` reports the model version | Every forecast row stores `model_version`, `feature_time` and `created_at`; the UI shows them next to the forecast |
| Health probe for the platform | Streamlit's built-in `/_stcore/health` for Cloud Run |
| Smoke test after a deploy | The deploy workflow checks that the UI answers and that the newest forecast file carries the champion's version |
| Prediction log | The forecast files themselves, one per run (SW06: in batch, the predictions file is the log) |

**Revisit if** the UI ever needs forecasts for inputs that are not precomputed, e.g. user-defined scenarios. Then a `/predict` endpoint would earn its place.

## D14 · Data validation on every pull

**Context.** The structure checks (segments, quarters, months, STATUS codes) did not look at the numbers themselves. A source that switched units, e.g. a rate delivered as a share (0.043) instead of a percentage (4.3), would have produced a complete but wrong feature table.

**Decision.** `validate_sources` also checks every value against a plausible range, and that no period lies after the run date. A failed check stops the run before anything is written, and the scheduled job turns red.

| Check | Bound | Observed 2010–2026 |
|---|---|---|
| SAKE rate, any segment | 0–50 % | 1.3–22.8 % |
| SAKE rate, national total | 1–15 % | 3.7–5.8 % |
| WEA | −30 to +30 | −10.4 (April 2020) to +13.7 |
| Inflation since 2010 | −10 to +15 % | −1.4 to +3.5 % |
| Latest quarter, week, month | not after the run date | – |

**Why these bounds.** Wide enough that a real crisis worse than COVID still passes (the job should not fail on real data), narrow enough to catch unit and scale changes, which shift values by a factor of 100. The national total has its own, tighter range because a scale error shows up there most clearly. The bounds are in `src/feature_pipeline/config.py`; drift on the inputs (gradual change within the bounds) is a separate check for MS3/MS4.

## D15 · `days_since_release` as audit column only (B1)

**Context.** The backfill now includes `month_end` rows at every calendar-month end between consecutive SAKE releases (B1). Each row stores `days_since_release` (as_of minus `sake_released`, in days) so the backtest can group by offset and show how forecast quality degrades as more time passes between a release and the nowcast.

**Decision.** `days_since_release` is an **audit column** only, not a model feature. It is in `AUDIT_COLUMNS` and excluded from `feature_columns()`.

**Why.** At inference time `days_since_release` can only be known after the SAKE release; using it as a feature would leak the exact offset into the model, forcing it to learn a time-decay that may not generalise. The evaluation already groups by bucket (0–30, 31–60, 61–90, 91+ days) to report how quality changes with offset, which is the monitoring purpose.

## D16 · Hierarchical reconciliation (B3 / MS3 scope)

**Decision.** Not yet. The 45 series are forecast independently. SAKE publishes rates, not counts, so the standard reconciliation constraint (sub-group counts sum to the total) cannot be applied directly. A rate-level reconciliation requires either count proxies or a specialised method (e.g., MinT on rates). 

**Update 2026-12-29.** Not done in MS4. The editorial summary of MS2 rates a note in the UI as enough; the app shows it on every page.

## D17 · WEA publication lag from the pull log (E2)

**Context.** Editorial point E2 asks to derive the true availability date for each WEA week from the first `download_date` on which that week appears in `raw/pull_log.csv`, instead of assuming a fixed `WEA_LAG_DAYS` offset. WEA weeks before the log started would continue to use `WEA_LAG_DAYS`.

**Decision.** Not yet implemented in MS3. The backfill uses the constant lag (currently 24 days) for all historical weeks, because the pull log only covers runs since the pipeline started. As the log accumulates, the empirical availability dates become more reliable than the fixed offset. Planned for MS4: read the log, compute per-week `first_seen_date`, and pass those dates to `build_features` instead of `as_of - WEA_LAG_DAYS`.

## D18 · Vintage-aware backfill (E3)

**Context.** Editorial point E3 asks to build each backfill row from the WEA/LIK file that was current at that `as_of` date, or to report how much the 2026 WEA revisions move the backtest MAE.

**Decision.** Not yet. The current backfill uses the newest WEA and LIK files for all historical rows, because past vintages were not stored before the pipeline started (D7 limitation). The pull log and raw files now grow: once enough vintages accumulate (MS4), the backfill can be rebuilt per-vintage.

**Update 2026-12-29 (MS3 A1).** The first version of this entry compared the change of `wea_13w` with the MAE of the model, which are different units. Now the forecast itself is compared: one forecast date (2026-10-15), one model, the same other inputs, once with the WEA download of 15.10. and once with that of 25.10. (`uv run python -m src.training_pipeline.wea_revision`; weeks that are only in the later download are left out).

| | Download of 15.10. | Download of 25.10. | Change |
|---|---|---|---|
| `wea_13w` (input) | 2.302 | 2.340 | +0.038 |
| National total, served average | 5.336 % | 5.346 % | +0.010 pp |
| National total, model with WEA and inflation | 5.611 % | 5.631 % | +0.021 pp |

Over all 45 segments the served forecast changes by 0.014 pp on average and by 0.032 pp at most (foreign, 55-64). This is small next to the backtest MAE of 0.498 pp, so the backfill keeps using the newest file. One revision is only one example: a larger one would move the forecast more.

## D19 · SAKE historical coverage before 2010 (B4)

**Context.** Reviewer B4 asked whether SAKE has quarterly values before 2010 for the national total and gender/nationality series and whether they are comparable.

**Finding (checked against `data/raw/exploration/sake_2026-10-15.csv`).** The BFS SAKE CSV contains quarterly rows back to 1991-Q1, but before 2010 only 5 series have non-missing (`STATUS=A`) values: national total, Swiss total, foreign total, male total (all ages), and female total (all ages). Every age-group breakdown (`DETAILS_DE` ≠ Total) and every gender × nationality combination is `STATUS=O` (missing) before 2010. The full 3-way breakdown (gender × nationality × age group = 45 segments) is only available from 2010-Q1 onwards.

**Decision.** Keep the scope at 2010Q1 as set in D7. No code change needed. Using the 5 pre-2010 series would create an unbalanced panel and complicate the pooled model for at most 76 extra training rows; the gain is negligible. The claim in an earlier version of this entry ("back to 2003Q1") was wrong; the actual earliest quarterly value is 1991-Q1 for the national total and gender-total series.

## D20 · Which model is served

**Context.** Reviewer B (MS3) removed the WEA and inflation features and got a lower error in the last 12 quarters, but a higher one in the 12 quarters before. Both results were reproduced.

**Comparison.** MAE in pp on the 28 reliable segments, `uv run python -m src.training_pipeline.train --offline`, snapshot of 2026-10-15:

| Model | 2023Q3–2026Q2 | 2020Q4–2023Q3 |
|---|---|---|
| With WEA and inflation | 0.543 | **0.634** |
| Without WEA and inflation | **0.478** | 0.726 |
| Average of both forecasts | 0.498 | 0.665 |
| Seasonal naive | 0.630 | 0.952 |
| Persistence | 0.672 | 0.727 |

**Decision.** The served forecast is the mean of the two models (`served_model` in `config/training.toml`). Both forecasts are stored next to it in every forecast row.

**Why.** WEA and inflation helped in the turbulent years after 2020 and hurt in the calm ones since. Nobody knows which kind of quarter comes next. The average is never the worst of the three, meets the target (D10) in the last 12 quarters, beats both baselines in both periods, and still reacts to new weekly data.

**Limits.**
- The average was tried after seeing the results of the two models, so its numbers are slightly optimistic. The realised error of the next releases (D23) is the fair test.
- The forecast does not get more accurate during a quarter (B4): over all 45 segments the MAE is 0.687 in the first 30 days after a release, 0.688 at 31 to 60 days and 0.687 later. The daily refresh keeps the estimate current, but not better. The README and the app say so.
- WEA and inflation are the same for all 45 segments on a date and there are only about 60 labelled quarters, so the model with these features can recognise single quarters instead of learning a relation.

**Alternatives considered.**

| Option | Why not |
|---|---|
| Only the model without WEA and inflation | Best in calm years, but the forecast would only change once a quarter, and it was clearly worse after 2020 |
| Only the model with them (MS3) | Misses the target |

## D21 · Promotion gate

**Context.** The new MAE was compared with the MAE stored with the champion, which was measured on another feature version and other test quarters (E2).

**Decision.** `src/training_pipeline/promotion.py`, all errors on the same backtest rows:
1. The new model must beat the seasonal naive baseline.
2. It must not be worse than the champion.
3. With the same error, it is promoted only if it was trained on a quarter the champion does not know. This is the normal retrain after a release.

**How the champion is scored.** Its recipe (parameters and feature columns, from the model card) is backtested again on the new feature version. The fitted champion itself is not scored on the test quarters, because it was trained on most of them and would look better than it is.

**Errors.** Only "not found" counts as "no champion". Login and network errors stop the run, and a champion whose card cannot be read is an error, not an infinite MAE.

## D22 · When a retraining is due

**Context.** The trigger was "this SAKE file is not in the pull log yet". The pull log is written before the validation. If that run or its training job failed, the next run saw a known file and the retraining was lost without a message.

**Decision.** The training pipeline writes the hash of the SAKE file it was trained on to `training/last_trained.json`. The feature pipeline asks for a training as long as the current file has another hash. Forcing a training (`force_train`) is still possible.

## D23 · Monitoring

**Decision.** After every inference run, `src/inference_pipeline/monitor.py` stores a report in the bucket (`monitoring/`):

| Check | Compared | Available |
|---|---|---|
| Input drift | WEA and inflation of today with the training data, z-score, DRIFT above 3 | daily |
| Stability | Forecasts of this run with the previous run, same target quarter | daily |
| Realised error | Last forecast for a quarter with the official rate | after each SAKE release |

DRIFT opens a GitHub issue and shows a warning in the app. It does not start a retraining: without new labels the new model would be the same (D4).

**Change from MS3.** The stability check compared `rate_t3`, a published value that cannot change between two releases, so it was always 0. It now compares the forecasts.

## D24 · Deployment

**Decision.** The Streamlit app runs on Cloud Run (`deploy.yml`): test, build, push, deploy a candidate without traffic, smoke test, switch. The smoke test checks that the app answers, that the newest forecasts come from the current champion, and that the page renders with the real data.

**Access.** GitHub logs in to Google Cloud without a key file (Workload Identity Federation, limited to this repository). Three service accounts: the pipelines may write to the bucket, the deployer may push images and deploy, the app may only read. Setup: `scripts/setup_gcp.sh`.

**Cost.** No minimum instance, so an idle app costs nothing. The price is a cold start of some seconds after a quiet night. At most two instances, which caps the bill.
