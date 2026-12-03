# STM metro: predicting major service interruptions

Take-home for the Toboggan Labs data-scientist challenge (Société de transport de Montréal open data, 2019-01-01 to 2025-09-30).
Everything below is computed by `python src/train_evaluate.py`; every result number in this file is read from `outputs/metrics.json` and `outputs/tables/` by the generating code, not typed by hand.

> **Reading guide (2 min):** section 1 = result, section 2 = the data problems I found (a numbered concern register), sections 3-4 = analysis and model, section 5 = what each stakeholder should do **and what the data cannot tell them**.

## 1. Executive summary

* **Target.** A *major interruption* is a Train incident lasting **>= 10 min** (2,036 of 29,167 Train incidents, **6.98%**). The 5 min industry benchmark is run as a sensitivity check (22.0% positive rate).
* **Predictive lift (2025 held-out test, 3,047 incidents, 229 majors, base rate 7.5%):**
  * **Tier 1, strict t=0 information only** (HistGradientBoosting): PR-AUC **0.243** (3.2x the base rate), ROC-AUC 0.716. Escalating the top 10% highest-risk incidents catches **25.3%** of majors at **19.0%** precision = **2.53x lift**.
  * **Tier 2, + early flags `CAT`/`KFS`/`Porte`**: PR-AUC **0.324** (4.3x), ROC-AUC 0.771; top 10% catches **35.4%** of majors at **26.6%** precision = **3.53x lift**. The gain over Tier 1 (+0.081 PR-AUC, 95% bootstrap CI [0.048, 0.113]) is almost entirely `CAT`, which may be partly endogenous (section 4.4).
  * This is a **triage aid, not an oracle**: most escalated incidents still turn out minor (precision 27% at the 10% level).
* **Reliability.** Raw counts say the Green line is the problem and Orange second. Normalised by planned km (2019-01 to 2023-09) the order is **Green 4.24 > Blue 3.50 > Yellow 2.87 > Orange 2.26** major incidents per 1M planned km: Orange carries 49% of the km but only 35% of the majors.
* **Management's question (volume vs reliability vs reporting).** Total Train incidents swing with factors that are not reliability (they fell 30% from 2019 to 2021 while planned km fell only 6%), and the *classification* fields drifted a lot (e.g. symptom `Exploitation stations` 0.8% -> 8.8%). The **duration bin is the most stable field**, so reliability should be tracked as **major incidents per 1M planned km**, not as total counts or cause shares.
* **Honesty box.** The data **cannot** quantify financial burden (CFO) or riders affected (Public Affairs). I give proxies and a data-collection list instead of inventing numbers (sections 5-6).

## 2. Data audit and limitations: the concern register

Every data issue below is detected and quantified in code (`src/data_loader.py::audit_summary`), and the "Handling" column specifies how the pipeline addresses it.

### A. File format and structure

| # | Concern | Evidence | Handling / implication |
|---|---|---|---|
| 1 | **Fake `.xls`**: both files are text CSVs with different delimiters | Incidents: `;`, UTF-8 BOM. Planned km: `,`. `read_excel` fails | `read_csv(sep=';', encoding='utf-8-sig')` and `sep=','` |
| 2 | **French decimal commas** in `KM planifié` | e.g. `16315,92` | `,` -> `.` before `float` |
| 3 | **Dirty `Ligne`** | 22 raw labels in Train rows (`Ligne 1, 2` vs `Ligne 2, 1`, `Non affecté`, `02-avr`) collapse to 6 clean categories. `02-avr` (1 Train row) is the Excel date-corruption of text `2-4`. `Non affecté`/`#`: 97 Train rows (103 across all rows) | Orders canonicalised; `02-avr` -> `Multi-ligne`; unknowns -> `Inconnue`. **Multi-line incidents are kept, not dropped**: 352 Train incidents with **29.8%** major rate vs **6.7%** for single-line (4.4x), so `Multi-ligne` is a strong feature |
| 4 | **Planned-km table has duplicate (line, day) rows** (fan-out risk) | 2,118 rows per line for 1,734 calendar days: the extra **1,536 duplicate rows are exactly the `KM planifié = 0` rows** (after dropping zeros: 0 duplicates). Each duplicated (line, day) pair is one positive-km row plus one zero-km row, spread across several `Période Exploitation` / `Type de Jour` values (all rows share `Tournée` = 001) | Aggregate to **line x month first**, assert unique key, then join. A naive `(date, line)` join would double-count incidents |
| 5 | **`#` as missing; `Code de lieu` is not just stations** | `#` used for NA in many columns. `Code de lieu` has **229** distinct values in Train rows (metro has 68 stations): 75 contain `/`, Garage, Atelier or Tunnel (inter-station tunnels, depots, workshops) | `na_values=['#']`. No join to an external station table is possible 1:1. Instead of 229-level one-hot encoding, location enters via **past-only smoothed rates** (low over-fit risk) |
| 5b | **Time-format drift** | `Heure de l'incident` is `HH:MM`, but **1,197** Train rows are `HH:MM:SS` with hour 24-25 (service day after midnight) | `hour % 24` on `Jour calendaire` (already the real calendar date) |

### B. Target definition and leakage

| # | Concern | Evidence | Handling / implication |
|---|---|---|---|
| 6 | **Station vs Train mixed** | 16,394 Station rows vs 29,167 Train rows. **100% of Station rows are `02 min et moins`**; station incidents do not affect service and use different start/end definitions (STM docs) | Modelling restricted to `T`. Keeping `S` would add ~16k guaranteed negatives and inflate ROC-AUC/accuracy |
| 7 | **Post-hoc causes** | `Cause primaire`/`Cause secondaire` are set after investigation; STM docs say trains can appear/update >30 days after month-end. The at-incident field is `Symptome` | Causes excluded; `Symptome` used |
| 8 | **Outcome-type fields (target leakage)** | `Heure de reprise` defines the duration. Major rate when the flag is set: `Urgence métro=1` **73.1%**, `Évacuation` filled **62.3%**, `Dommage matériel=1` **32.6%** (base 7.0%). They are triggered *because* the incident is already serious | Excluded (enforced by `assert_no_post_hoc`). Only `CAT` (16.2% vs 4.0%), `KFS` (11.0% vs 6.8%) and `Porte` (6.3% vs 7.1%) go into the Tier 2 ablation |
| 9 | **Duration is 8 text bins; clock times unreliable** | `Incident en minutes` is ordinal text; 56.4% of Train incidents are in `02 min et moins` (72.1% counting Station rows). No Train row has a missing start/end time, but **181 rows in the `<=2 min` bin have an end-minus-start clock difference > 2 min (max 1,202 min)** | The published bin is the label; durations are never recomputed. Per STM docs, the "incident time" for trains is the start of the *customer delay*, so this is **delay duration**, not total incident duration |

### C. Coverage and trends

| # | Concern | Evidence | Handling / implication |
|---|---|---|---|
| 10 | **2-year planned-km gap** | Incidents to 2025-09-30; planned km only to 2023-09 | Normalised analysis only on 2019-01..2023-09. `KM planifié` is **not** a model feature (it would be missing for the whole 2024-2025 validation/test period) |
| 11 | **Partial years and 30-day reporting lag** | 2023 km covers 9 months; 2025 incidents cover 9 months. 2025 monthly Train counts for Apr-Sep (247-311) are well below the same months of 2024 (345-535): 1,670 vs 2,521 Train incidents in Apr-Sep (34% lower), and major incidents fall by a similar amount (125 vs 189, 34% lower) | I cannot separate **right-censoring** from a real decline (both minor and major counts drop together). Sensitivity: test restricted to Jan-Jul 2025 gives the same result (Tier 2 HGB PR-AUC 0.326 vs 0.324). Rates are used instead of yearly totals |
| 12 | **Structural break 2020-21** | Train incidents 5,079 (2019) -> 3,710 (2020) -> 3,565 (2021) (27% drop) while planned km moved 89.9M -> 88.0M -> 84.3M. Customer-related incidents fell 24% but non-customer incidents fell 29% too | A pandemic effect is plausible but **the data do not isolate it**, so I do not claim it. Normalised major rate was flat in 2020 (2.89 vs 3.05) |

### D. Reporting consistency

| # | Concern | Evidence | Handling / implication |
|---|---|---|---|
| 13 | **Classification drift** | `Symptome = Exploitation stations`: 0.8% (2019) -> 8.8% (2025). `Exploitation trains`: 12.3% -> 4.0% (2024) -> 5.3% (2025). These two symptoms carry a very low major rate (0.5% and 0.8%) | Cause/symptom shares are **not** used for trend claims. Symptom is the top Tier 1 feature, so its drift is a model-risk (monitoring needed) |
| 14 | **`Type de matériel` mostly missing** | `Non affecté` in 81.2% (2019) rising to 90.6% (2024) of Train incidents; only 2,915 MR-73 and 1,230 MPM-10 | Kept as a 3-level category (`MR-73`/`MPM-10`/`Autre/NA`). **No fair old-vs-new fleet reliability comparison is possible** |
| 15 | **Internal contradictions** | (a) `Année civile` disagrees with `Jour calendaire` in 7 Train rows and `Mois calendrier` in 57 (service day vs calendar day). (b) 304 Train incidents start 02:00-04:59 with a 0.7% major rate (post-service work). (c) `Porte=0` but a door number filled: 1,219; `Porte=1` but no door number: 1,335 | (a) all splits use `Jour calendaire` only. (b) left in; negligible effect. (c) `Porte` is logged inconsistently and carries no signal (see ablation) |

### E. Business questions

| # | Concern | Handling |
|---|---|---|
| 16 | CFO wants **financial burden**; Public Affairs wants **riders affected**. The data has no cost, repair, overtime, compensation, ridership or OPUS fields | Stated explicitly; proxies + data-collection list in sections 5-6. No cost or rider numbers are invented |

## 3. Reliability analysis

Window: 2019-01 to 2023-09 (where planned km exists). Single-line Train incidents only; 352 multi-line and 97 unknown-line incidents cannot be assigned to a line's km.

![Counts vs normalized](outputs/figures/fig1_counts_vs_normalized_rate.png)

| Line | Major incidents | Planned km (M) | **Major per 1M km** | Share of majors | Share of km | Delay-min lower bound per 1M km |
|---|---|---|---|---|---|---|
| Verte | 627 | 147.8 | **4.24** | 49.1% | 36.2% | 152.1 |
| Orange | 450 | 198.8 | **2.26** | 35.2% | 48.7% | 96.1 |
| Bleue | 134 | 38.2 | **3.50** | 10.5% | 9.4% | 143.6 |
| Jaune | 67 | 23.3 | **2.87** | 5.2% | 5.7% | 117.2 |

**Answering management's three-way question**

1. **Service volume.** Raw counts mis-rank the lines: Orange is 2nd by count but runs 49% of planned km, so after normalising it has the *lowest* major rate; Green stays the highest; Blue and Yellow look small in counts but rank 2nd and 3rd by rate. Yearly, the system rate was 3.05 (2019), 2.89, 3.11, 3.27, then 4.24 for Jan-Sep 2023 (Green: 3.16 -> 4.42 -> 7.00). The 2023 figure covers 9 months (seasonality not controlled), so treat the rise as a **flag to investigate**, not a conclusion. Planned km is a *plan*, not delivered service.
2. **Reliability.** Major-incident *counts* were stable 2019-2022 (274, 254, 262, 276) while *total* Train incidents moved a lot (5,079 -> 3,565 -> 4,206). So the *share* of majors rose through 2022 (5.4% in 2019, 6.6% in 2022) because minor incidents declined, not because majors multiplied. From 2023 majors do rise (276 in 2022, 345 in 2023, 396 in 2024; share 7.8%), so the late rise in the rate is not only a denominator effect. Total counts are a poor reliability KPI.
3. **Reporting / classification consistency.** Duration-bin mix is stable (54.5%-58.5% of Train incidents `<=2 min` in every year 2019-2025), while symptom taxonomy, fleet-type completeness and line labelling drift (section 2, items 13-15; multi-/unknown-line share 1.3% -> 2.8%). **Recommendation: track `major (>=10 min) incidents per 1M planned km` by line (plus the >=5 min benchmark), and treat symptom/cause shares as unreliable for trends.**

![Duration and heatmap](outputs/figures/fig2_duration_and_dow_hour_heatmap.png)

The duration distribution is extremely right-skewed (56.4% `<=2 min`, 1.8% `30+ min`). The major rate is **not** highest in the weekday rush: it peaks late evening (hour 22: 10.1%) and Sunday evenings; `is_rush_hour` has about zero permutation importance.

## 4. Predictive framework

### 4.1 Target
* **Primary: >= 10 min** (6.98% positive). Delays under 10 min are routine (the 5-9 min bin alone is 15% of Train incidents), so escalating on it would flood the control room; 10 min is the first bin edge above that and still leaves 2,036 positives to learn from.
* **Not >= 30 min:** only 524 events (1.8%, 54 in 2025), too rare to model reliably. I report how well the major-incident score captures them instead.
* **Sensitivity: >= 5 min** (22.0% positive), the STM-documented industry benchmark.

### 4.2 Features and anti-leakage audit

| Field | Known at t=0? | Decision |
|---|---|---|
| `Ligne` (cleaned, incl. `Multi-ligne`), `Symptome`, `Type de matériel`, hour/day/month, rush/weekend flags | Yes | **Tier 1** |
| Station and line **past-only** major rate + station past volume | Yes (earlier days only) | **Tier 1**; leakage test passed (300 incidents recomputed from scratch, max error 0) |
| `KFS`, `Porte`, `CAT` | Probably within minutes, timestamps unknown | **Tier 2** (ablation) |
| `Cause primaire/secondaire` | No (post-investigation, >30 d lag) | Excluded |
| `Heure de reprise` | No (defines the target) | Excluded |
| `Urgence métro`, `Évacuation`, `Dommage matériel` | No (triggered by severity) | Excluded |
| `KM planifié` | Missing 2023-10 onward | Not a feature |
| `Code de lieu` raw (229 values) | Yes | Only via past-only smoothed rate (no 229-level one-hot) |

Past-only rates use outcomes from **strictly earlier calendar days**, smoothed toward the network-wide past rate (pseudo-count 20). Note that station past volume ranks high in Tier 1; it probably acts as a proxy for location identity/type (busy stations vs depots and tunnels), which I have not verified.

### 4.3 Validation
* **Train 2019-2023** (21,056 incidents, 6.7% positive) | **validation 2024** (5,064, 7.8%; 396 positives; picks hyper-parameters) | **test 2025** (3,047, 7.5%; 229 positives; scored once). No random split: the system will always score *future* incidents, and prevalence and taxonomy drift over time.
* Honest note: as a check, a random 70/30 split of the same Tier 2 HGB gives PR-AUC 0.310 vs 0.324 on the time split. **The random split did not inflate the score here** (features are already past-only), so the time split is chosen for deployment realism, not because it changes the number.
* Hyper-parameters: small grids (logistic regression C; HGB learning rate/iterations/leaves/min leaf), chosen on 2024 PR-AUC. HGB `early_stopping=False` (sklearn's default uses a *random* internal split). Models are **not** refit on train+val so validation-derived thresholds stay valid.
* Models: LogisticRegression (transparent baseline, one-hot incl. hour/day/month) vs HistGradientBoosting.

### 4.4 Results and ablation (test 2025, >= 10 min)

Random-ranking PR-AUC = base rate = 0.075. Precision/recall/lift are for flagging the top 10% (305 incidents) by score.

| Model | Val PR-AUC | **Test PR-AUC** [95% CI] | ROC-AUC | Brier | Precision@10% | Recall@10% | Lift@10% |
|---|---|---|---|---|---|---|---|
| Tier 1 LogReg | 0.221 | **0.217** [0.169, 0.261] | 0.695 | 0.0645 | 18.0% | 24.0% | 2.40x |
| Tier 1 HGB | 0.232 | **0.243** [0.193, 0.292] | 0.716 | 0.0640 | 19.0% | 25.3% | 2.53x |
| Tier 2 LogReg (+KFS/Porte/CAT) | 0.342 | **0.289** [0.234, 0.337] | 0.742 | 0.0617 | 24.3% | 32.3% | 3.23x |
| **Tier 2 HGB (+KFS/Porte/CAT)** | 0.367 | **0.324** [0.269, 0.377] | 0.771 | 0.0595 | 26.6% | 35.4% | 3.53x |

* **Early signals add real value:** Tier 2 - Tier 1 PR-AUC = +0.072 (LogReg, CI [0.047, 0.096]) and +0.081 (HGB, CI [0.048, 0.113]); paired-bootstrap probability of a positive gain = 100%. Gradient boosting beats logistic regression in both tiers, but the CIs overlap, so that gap is small.
* **Trade-off (partial endogeneity):** `CAT` (traction-power cut) is the top Tier 2 feature (permutation importance 0.168 PR-AUC; `CAT=1` has 16.2% major rate vs 4.0%, and 6.5% vs 0.3% for >=30 min). A power cut is often a *response* to a serious event and we do not know *when* it is logged, so Tier 2's gain is an **upper bound** for a true t=0 system. `KFS` adds a little (0.016); `Porte` adds nothing (0.0000), consistent with its inconsistent logging.
* **Symptom** is the top Tier 1 feature (0.119): `Feu, fumée, odeur…` 17.4% and `Équipements fixes` 11.2% major rate vs `Exploitation trains` 0.8%.

![PR and calibration](outputs/figures/fig3_pr_curves_and_calibration.png)

![Permutation importance](outputs/figures/fig4_permutation_importance.png)

### 4.5 Calibration
Brier skill vs a constant train-prevalence forecast is 0.144 (Tier 2 HGB) and 0.080 (Tier 1 HGB). Curves track the diagonal, but the models **under-predict slightly** (Tier 2 HGB mean prediction 0.065 vs observed 0.075) because the base rate rose from 6.7% (train) to 7.5% (test). Use scores for **ranking** now; recalibrate (isotonic/Platt on the latest months) before reading them as probabilities.

### 4.6 Threshold strategy
Raw probability cut-offs are fragile here: the base rate is only 7.5% and it drifted from 6.7% to 7.5% (section 4.5). Instead, **alert tiers are score cut-offs fixed on the 2024 validation quantiles and applied unchanged to 2025**, so the escalation volume is predictable (flagged share on test stays close to the target 5/10/25%).

Tier 2 HGB (test 2025):

| Alert level | Val cut-off | Share flagged | Precision | Recall | Lift | Share of >=30 min events caught |
|---|---|---|---|---|---|---|
| P1 (val top 5%) | 0.192 | 5.5% | 33.3% | 24.5% | 4.44x | 44.4% |
| P2 (val top 10%) | 0.143 | 10.7% | 26.4% | 37.6% | 3.51x | 57.4% |
| P3 (val top 25%) | 0.070 | 25.5% | 18.8% | 63.8% | 2.50x | 79.6% |

Tier 1 HGB at the same quantiles: P2 precision 18.9%, recall 25.3%, catches 31.5% of >=30 min events (only 54 such events in the 2025 test set, so those percentages are noisy).

### 4.7 Sensitivity checks
| >= 5 min target (test) | PR-AUC | ROC-AUC | Precision@10% | Recall@10% | Lift@10% |
|---|---|---|---|---|---|
| Tier 1 LogReg | 0.392 | 0.678 | 48.5% | 20.1% | 2.01x |
| Tier 1 HGB | 0.405 | 0.692 | 51.8% | 21.5% | 2.14x |
| Tier 2 LogReg | 0.465 | 0.725 | 53.4% | 22.1% | 2.21x |
| Tier 2 HGB | 0.494 | 0.749 | 56.7% | 23.5% | 2.35x |

Base rate is 24.2%. Conclusions are unchanged (Tier 2 > Tier 1; HGB >= LogReg), but lift looks lower (2.35x) partly because it is mechanically capped at about 4.1x when the base rate is 24.2% (precision cannot exceed 100%). Right-censoring check (test = Jan-Jul 2025 only): Tier 2 HGB PR-AUC 0.326, lift 3.59x: no material change.

## 5. Stakeholder recommendations

### VP Operations: tiered escalation playbook
Score every Train incident at declaration with **Tier 1** (line, symptom, fleet, time, location history), then **re-score with Tier 2 when `CAT`/`KFS` are logged**.

| Level | Trigger | What the test set says |
|---|---|---|
| **P1: immediate escalation** | Tier 2 score >= 0.192 | 33.3% of flagged incidents become majors (4.4x base); flags 5.5% of incidents; catches 44% of >=30 min events |
| **P2: supervisor alert** | score >= 0.143 | 26.4% precision, 37.6% of all majors, 57% of >=30 min events |
| **P3: watch-list** | score >= 0.070 | 64% of majors, 80% of >=30 min events, but only 18.8% precision |
| Routine | below P3 | the remaining 74% of incidents still contain 36% of majors, so routine handling is not 'no risk' |

Signal guidance: `CAT=1` (**16.2%** major rate vs 4.0%) should never be ignored; `KFS=1` (11.0%) is a mild upgrade; `Porte` should not drive decisions. Because Tier 2 adds 0.08 PR-AUC, **logging `CAT`/`KFS` with timestamps in the control-room system is a high-leverage improvement**. Review monthly: the symptom taxonomy drifted, so scores can degrade.

### CFO: prioritisation and the financial question
* **What the data cannot give:** there are **no cost, repair, overtime, penalty or compensation fields**. *Financial burden cannot be quantified from this dataset*, and I have not attempted to.
* **What can be said:** prioritise by **severity x exposure**. Lower-bound delay minutes per 1M planned km (bin lower bounds, so the open-ended `30+` bin is understated; 2019-01..2023-09): Green 152 > Blue 144 > Yellow 117 > Orange 96. This is a ranking aid, **not dollars**.
* **Confidence:** the model's 95% intervals (section 4.4) are wide because only 229 majors are in the test year; fund pilots on the P1/P2 tiers rather than assuming exact lift.
* **Data needed to size the burden:** cost per incident (labour, repair, parts), overtime hours by incident number, compensation/refund costs, maintenance work orders linked to `Numero d'incident`, and delivered (not only planned) service km.

### Public Affairs / Safety: user impact and rare severe events
* **What the data cannot give:** there is **no ridership, OPUS-tap or train-load data**, so **riders affected cannot be computed**.
* **Proxy (counts only, no ridership invented):** rush-hour (weekday 6-8 h and 15-18 h) major incidents by line: Green 267, Orange 211, Blue 58, Yellow 26 (>=30 min: 67/49/12/2). Weight by duration, and by line ridership once available (Orange and Green are assumed to be the highest-ridership lines from general knowledge; the data does not show it).
* **Rare severe events (>= 30 min):** 524 incidents (1.8%); 39% on Green and 36% on Orange. They are **not concentrated in rush hour** (27% vs 32% of all Train incidents), so communications cannot rely on a time-of-day rule. Counts per year: 2019: 67, 2020: 77, 2021: 75, 2022: 78, 2023: 71, 2024: 102, 2025: 54 (2024 stands out; 2025 is Jan-Sep).
* **Communication triggers:** (1) any **P1/P2** alert, which catches 44%/57% of >=30 min events in test; (2) `CAT=1` (6.5% of CAT incidents last >=30 min vs 0.3% without); (3) an operational judgement, not tested on this data: any incident still open after 10 min during rush hour.

## 6. Future data collection roadmap
1. **Close the planned-km gap (2023-10 to 2025-09)** and add *delivered* km; enables normalised reliability through today and `km` as a feature.
2. **Timestamp the early flags** (`CAT`, `KFS`, `Urgence métro`, evacuation): when were they set relative to delay start? This resolves the `CAT` endogeneity question and defines a true t=0 model.
3. **Link ridership (OPUS taps / train loads)** by line, station and 15-min slot: replaces the rush-hour proxy with riders affected.
4. **Link cost data** (repair, overtime, compensation, work orders) by `Numero d'incident`: gives the CFO real financial burden.
5. **Fix ETL schema drift:** the `02-avr` Excel corruption (store line as a list/ID), `HH:MM` vs `HH:MM:SS` and hours >= 24, `Porte`/`Porte de voiture` consistency, service-day vs calendar-day fields, and publish minutes (not only 8 bins) and clean start/end timestamps.
6. **Standardise taxonomy and keep a changelog** (symptom `Exploitation stations` growth; `Type de matériel` completeness); publish a `report_date`/revision column so reporting lag and censoring can be measured.
7. **Add a location dimension table** (station vs tunnel vs depot) with coordinates.

## 7. How to reproduce

```bash
cd DS_challenge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/train_evaluate.py          # about a minute: tables, 4 figures, outputs/metrics.json
jupyter nbconvert --to notebook --execute --inplace notebooks/stm_analysis.ipynb
```

Raw files are in `data/` (open data from the Ville de Montréal, renamed to ASCII; the originals are `Incidents métro_20260707.xls` and `Kilométrage métro planifé_20260707.xls`). Seeds are fixed (`SEED=42`); numbers reproduced exactly across two runs (Python 3.9, pandas 2.3.3, scikit-learn 1.6.1).

```
DS_challenge/
├── README.md
├── requirements.txt
├── data/                    raw files (fake .xls = CSV)
├── src/
│   ├── data_loader.py       parsing, cleaning, trap fixes, audit counts
│   ├── features.py          leakage-free features + past-only leakage test
│   └── train_evaluate.py    reliability tables, time split, models, metrics, figures
├── notebooks/stm_analysis.ipynb   executed walkthrough
└── outputs/{figures/, tables/, metrics.json}
```

## 8. Limitations and what I would do next
* 229 test positives: intervals are wide (section 4.4). Results on the rare >=30 min class rest on only 54 test events.
* Prevalence and taxonomy drift: monitor symptom mix and recalibrate monthly; refit on train+val before deployment.
* Tier 2 uses flags whose logging time is unknown (upper bound); Tier 1 is the defensible t=0 number.
* No hyper-parameter search beyond small grids, and no per-line models: deliberately simple, as the signal is limited by the available fields.
* 2025 is Jan-Sep and may be right-censored; the sensitivity check suggests the results hold.
