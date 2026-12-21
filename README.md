# Garbha Analytics — IVF Embryo Selection & ROI Decision Support

An end-to-end **CRISP-DM** data science project and interactive **Streamlit** application that estimates pre-transfer IVF clinical pregnancy probabilities, explains every score transparently using exact log-odds contributions, and simulates the trade-off between **variable lab cost savings** and **missed viable pregnancies**.

> **Disclaimer:** This is a research and portfolio prototype built on historical anonymised datasets. It is **not** a clinical diagnostic tool and should not be used for real medical or treatment decisions.

---

## Business Problem & Objectives

Assisted Reproductive Technology (ART) / IVF procedures carry high financial and emotional costs. Clinics face significant **interobserver variability** in manual embryo grading and delayed outcome feedback (up to ~4 months).

| CRISP-DM Dimension | Definition |
|---|---|
| **Client Context** | Indian fertility hospital chain specialising in ART / IVF |
| **Objective** | Maximise ART / IVF clinical pregnancy success rate per transfer |
| **Constraint** | Minimise expenditure allocated to lower-grade embryos |
| **Business Success Criteria** | Lift ART procedure success rate by **≥ 10%** *(reported as both relative lift and percentage-point absolute lift)* |
| **Economic Success Criteria** | Cut **≥ 25%** of transfer/lab work spent on lower-grade embryos, while tracking missed viable pregnancies (false negatives) |
| **ML Framing** | Binary classification & calibrated probability ranking for `clinical_preg` using **strictly pre-transfer features** |

---

## Multi-Cohort Strategy (Why the 4 Datasets Were NOT Merged)

All four raw clinical Excel exports were audited, but they were intentionally **kept separate** rather than concatenated into a single table—they share no common patient ID, come from distinct clinic formats/studies, and use incompatible units (for example, `AMH` in `ng/ml` vs `pmol/L`).

| Cohort | Raw Shape | Missingness | Key Audit Catch | Role in This Project |
|---|---|---|---|---|
| **`Data2`** (`Sheet1`) | 190 × 52 | 13.7% *(0 nulls on core cols)* | 19 repeat patients (`170` unique IDs); `Good blast` is a **category code**, not a count | **Primary ML Pilot (Model A):** embryo selection & ROI simulator (`68` positive / `122` negative = `35.8%`) |
| **`Data`** (`Sayfa1`) | 755 × 23 | 17.5% | Patient names (PII), no embryo grade column, `AMH` 79.7% null, skewed `Clinical pregnancy` | **Planned Model B:** live-birth prognosis (`406` vs `349`) after hashing IDs & dropping `BHCG`/post-birth leakage |
| **`Data1`** (`mother` / `offspring` / `elisa`) | 146×19 / 152×5 / 42×3 | 14.2% / 52.0% / 0% | Merged headers, `good-quality embryo(%)` max = `125.0%`, `97` exact duplicates in `offspring` | **Biomarker EDA:** exploratory `BMP15` and `LIF` checks |
| **`Data3`** (`ART Treatment...`) | 604 × 70 | 42.3% | `AMH` 70.7% null, `AFC` 88.6% null, `BMI` min = `0.0`, sensitive fields (`Religion`, `Tribe`) | **Benchmarking & Planned Model C:** Grade 1–4 curve + `101` cancelled cycles |

*(Raw `.xlsx` files are strictly excluded from version control via `.gitignore` to protect patient privacy; only anonymised processed CSVs reside in `data/processed/`.)*

---

## Key Audit, Feature Engineering & Statistical Findings (`Data2`)

### Data Preparation (`190 × 52` → `190 × 59`, 0 Missing Cells)
* **Leakage removal:** Dropped all **8 post-transfer columns** (`Result`, `Biochemical`, `Ectopic`, `Twin`, `Triplet`, `Miscarriage`, `Ongoing`, `Remark`), high-null `SER` (91.1% missing), and ambiguous post-selection `Remain set`.
* **Privacy & grouping:** Replaced clinic case numbers (`Fc no`) with anonymised `patient_group_id` (`P001`–`P170`) for leak-free **`StratifiedGroupKFold`** validation.
* **Mixed-text & regex parsing:** Parsed Husband/Donor split strings (e.g., `"13H, 8D"` → `21`), cleaned casing/whitespace mismatches across `Cause`, `Protocol`, `Trigger`, and `endo prep`, and mined **126 raw free-text embryo notes** into **7 developmental stages** plus Gardner grade flags (`3–6 AA/AB/BA`).
* **Anomaly handling:** Flagged **2 inter-field grading discrepancies** (`grading_mismatch_flag = 1`), capped and flagged 1 cycle where `2PN > M2` (`fertilization_rate = 1.125`), and preserved valid physiological extremes (such as `BMI = 15.0`).
* **Kitchen-A vs Kitchen-B separation:** All imputers, `StandardScaler`, and `OneHotEncoder` steps sit **inside `sklearn.Pipeline`** so validation folds never leak into preprocessing.

### Statistical & Confounding Insights
* **Manual batch grade (`emb_g_p`):** `'g'` achieves **46.0%** (`52/113`) vs `'p'` **20.8%** (`16/77`) — $\chi^2 = 11.62$, $p = 0.00065$, **Odds Ratio = 3.25**.
* **Strongest engineered flags (surviving BH-FDR correction):**
  * `is_d5_good_blast_flag = 1`: **59.1%** (`26/44`) vs **28.8%** (`42/146`)
  * `is_d5_no_blast_flag = 1`: **6.9%** (`2/29`) vs **41.0%** (`66/161`)
  * `has_top_gardner_flag = 1`: **64.3%** (`9/14`) vs **33.5%** (`59/176`) *(nominal; attenuated after BH-FDR)*
* **Hidden coding trap caught:** `Good blast` code `1` (expanded/full blast, **60.5%**) outperforms code `2` (sub-optimal blast, **29.3%**) — treating it as an ordinal number would invert the signal.
* **Confounding by indication:** Stimulation drug `F` (41.5%) appears superior to `M` (11.1%), but `F` patients had median Age **30** / AMH **4.4 ng/ml** vs Age **39** / AMH **1.5 ng/ml** on `M` (Kruskal-Wallis $p < 10^{-9}$ for both).
* **Small-sample caution (`Data3`):** `Grade 2.5` (52.6%, $n=19$) vs `Grade 1` (37.8%, $n=37$) is not statistically distinguishable (Fisher exact $p = 0.39$) and is confounded by transfer day (`100%` Day-5 vs `37.8%` Day-5).

---

## Modelling & Validation Results

Evaluated using **5×5 Repeated `StratifiedGroupKFold` (25 leak-free grouped folds)** grouped by `patient_group_id`.

| Model (Feature Count) | Train AUC | Val AUC (± SD) | Overfit Gap | Val PR-AUC | Fold Brier | Fold LogLoss |
|---|---:|---:|---:|---:|---:|---:|
| Curated: Extra Trees (balanced, 30f) | 0.8741 | 0.7078 (± 0.0745) | 0.1663 | **0.5998** | 0.2195 | 0.6294 |
| Curated: Extra Trees (`d=4`, 30f) | 0.8681 | **0.7064** (± 0.0733) | 0.1617 | 0.5988 | **0.2086** | **0.6041** |
| **Pilot: Embryo+Stage LogReg L2 (8f)** | 0.7352 | **0.6947** (± 0.0690) | **0.0405** | 0.5682 | 0.2113 | 0.6122 |
| Curated: Random Forest (`d=4`, 30f) | 0.9397 | 0.6931 (± 0.0816) | 0.2466 | 0.5886 | 0.2117 | 0.6135 |
| Curated: Gradient Boosting (`d=2`, 30f) | 0.9634 | 0.6571 (± 0.0810) | 0.3063 | 0.5376 | 0.2230 | 0.6439 |
| Rule Baseline: `emb_g_p` Only (1f) | 0.6323 | 0.6320 (± 0.0635) | 0.0003 | 0.4387 | 0.2181 | 0.6266 |
| No-Grade Bio/Lab Only: LogReg L2 (25f) | 0.7496 | 0.5217 (± 0.0792) | 0.2279 | 0.4122 | 0.2558 | 0.7119 |
| Dummy (Prior Baseline) | 0.5000 | 0.5000 (± 0.0000) | 0.0000 | 0.3582 | 0.2321 | 0.6571 |

### Why 8-Feature L2 Logistic Regression Was Chosen for the Pilot
* **Minimal AUC gap, ~4× smaller overfitting gap:** Trails 30-feature Extra Trees by only `0.0117` Val AUC while cutting `Train − Val` gap from `0.1617` down to **`0.0405`**.
* **Unweighted beats `balanced` for decisions:** Class balancing added just `+0.0014` AUC to Extra Trees while worsening probability calibration (Brier `0.2086 → 0.2195`).
* **Transparent for clinicians:** Requires only **8 reliable transfer-day inputs**, spreads probabilities cleanly (`3.7%`–`79.1%`), and provides exact per-feature log-odds attributions.
* **Challenger retained:** `model_extra_trees_curated.joblib` is kept for re-evaluation once larger multi-centre datasets are collected.

---

## Business ROI Evaluation & 3-Tier Triage (Out-of-Fold, $n = 190$)

Baseline clinical pregnancy rate: **`35.8%` (`68/190`)** → `+10%` relative lift target = **`39.4%`**, `+10 pp` absolute lift target = **`45.8%`**.  
*(Because hospital billing data is not in the source Excel files, illustrative ₹ savings below assume **`₹25,000`** variable lab/transfer cost per attempt—fully editable inside the Streamlit simulator.)*

| Strategy | Kept / Skipped | Cost / Cycle Cut | Success Rate | Abs. Lift | Rel. Lift | Missed Pregnancies (FN) | Est. Saved / 100 Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manual Rule (`emb_g_p == 'g'` only) | 113 / 77 | 40.5% | 46.0% (52/113) | +10.2 pp | +28.6% | 16/68 (23.5%) | ₹10.13 Lakhs |
| **`LogReg 8f @ th = 0.25`** *(low-regret KPI hit)* | 142 / 48 | **25.3%** | **43.7%** (62/142) | +7.9 pp | **+22.0%** | **6/68 (8.8%)** | ₹6.32 Lakhs |
| **`LogReg 8f @ th = 0.31`** *(hits +10 pp abs. too)* | 110 / 80 | 42.1% | 46.4% (51/110) | **+10.6 pp** | **+29.5%** | 17/68 (25.0%) | ₹10.53 Lakhs |
| `Extra Trees 30f @ th = 0.29` | 129 / 61 | 32.1% | 41.1% (53/129) | +5.3 pp | +14.8% | 15/68 (22.1%) | ₹8.03 Lakhs |
| `Extra Trees 30f @ th = 0.32` | 101 / 89 | 46.8% | 49.5% (50/101) | +13.7 pp | +38.3% | 18/68 (26.5%) | ₹11.71 Lakhs |

### Recommended 3-Tier Clinical Workflow (`LogReg 8f`, OOF)

| Triage Tier | Cycles (`n`, %) | Observed Pregnancy Rate | 95% Wilson CI | Action |
|---|---:|---:|---:|---|
| **Tier 1: Priority (`p ≥ 0.40`)** | 74 (38.9%) | **48.6%** (36/74) | 37.6%–59.8% | Primary transfer set |
| **Tier 2: Standard / Counsel (`0.25 ≤ p < 0.40`)** | 68 (35.8%) | **38.2%** (26/68) | 27.6%–50.1% | Counsel patient; pair with clinician judgment |
| **Tier 3: Deprioritise / Review (`p < 0.25`)** | 48 (25.3%) | **12.5%** (6/48) | 5.9%–24.7% | Flag for senior embryologist review before spend |

---

## Interactive Streamlit App (`app/app.py`)

Built with **Streamlit** and **Plotly** with cloud-safe relative paths and automatic pipeline fallback:

1. **Live Embryo Scorer:** One-click scenario presets, implantation probability gauge, triage tier badge, and an exact **"Why This Score?"** log-odds contribution bar chart.
2. **Compare Batch A vs B:** Side-by-side ranking tool to help choose which embryo batch to prioritise for transfer.
3. **ROI Threshold Simulator:** Interactive sliders for probability cutoff, variable lab cost (₹), and annual clinic transfer volume—plus hoverable frontier plots and one-click CSV policy export.
4. **Cohort & Model Explorer:** Filterable out-of-fold distribution (`n = 190`), live triage summary table, and Pilot (`LogReg 8f`) vs Challenger (`Extra Trees 30f`) scatter comparison.

---

## Project Structure

```text
ivf-embryo-decision-support/
├── app/
│   └── app.py                         # Interactive 4-tab Streamlit + Plotly studio
├── data/
│   └── processed/                     # Anonymised CSVs only (raw .xlsx gitignored)
│       ├── data2_cleaned.csv
│       ├── data2_oof_predictions.csv
│       └── phase6_roi_logreg.csv
├── docs/
│   ├── project_charter.md
│   └── data_dictionary.md
├── models/
│   ├── model_logreg_embryo_stage.joblib
│   └── model_extra_trees_curated.joblib
├── Notebooks/
│   ├── 01_data_audit.ipynb
│   └── 02_eda_and_stats.ipynb
├── src/
│   ├── config.py
│   ├── audit.py
│   ├── data_prep.py
│   ├── features.py
│   ├── train.py
│   └── evaluate_roi.py
├── .devcontainer/
│   └── devcontainer.json
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start (Local Setup)

```bash
# 1. Clone the repository
git clone [https://github.com/KantamoniManoj/ivf-embryo-decision-support.git](https://github.com/KantamoniManoj/ivf-embryo-decision-support.git)
cd ivf-embryo-decision-support

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive app
streamlit run app/app.py
```

### Reproducing the Pipeline (Optional — Requires Local Raw Files)
Place the raw Excel cohort inside `data/raw/` locally (never commit raw files), then run:
```bash
python src/data_prep.py
python src/train.py
python src/evaluate_roi.py
```

---

## Limitations & Next Steps

* **Small single-cohort sample ($n = 190$):** Wide confidence intervals across subgroups; prospective multi-centre Indian hospital validation is needed before clinical deployment.
* **Actual hospital cost integration:** Replace the editable ₹25,000 placeholder with real lab, freezing, medication, and consultation costs (including patient delay costs).
* **Lab shorthand confirmation:** Verify exact clinic definitions for `SER`, `Zone`, `Morphology`, `Trigger`, and `HRT L` with lead embryologists.
* **Next-stage roadmap:**
  * **Model B (`Data`, $n = 755$):** Pre-transfer live-birth prognosis with hashed-ID `GroupKFold`.
  * **Model C (`Data3`, $n = 604$):** Pre-stimulation cycle cancellation risk prediction (excluding sensitive demographic attributes).
  * **Multimodal v2:** Fuse time-lapse embryo microscopy images (CNN / Vision Transformer) with structured clinical features to directly reduce interobserver grading subjectivity, plus automated drift monitoring.

---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `SciPy` · `scikit-learn` · `Joblib` · `Plotly` · `Streamlit`

---

## Author

**Kantamoni Manoj**  
B.Tech in Computer Science & Engineering (Data Science), Marri Laxman Reddy Institute of Technology and Management (MLRITM), Hyderabad  
GitHub: [@KantamoniManoj](https://github.com/KantamoniManoj) · Repo: [ivf-embryo-decision-support](https://github.com/KantamoniManoj/ivf-embryo-decision-support)