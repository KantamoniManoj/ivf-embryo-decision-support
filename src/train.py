import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA_PATH = Path(
    "C:\\Users\\manoj\\OneDrive\\Desktop\\Garbha Analytics\\data\\Processed\\data2_cleaned.csv")
OUT_MODEL_DIR = Path("models")
OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
y = df["clinical_preg"].values
groups = df["patient_group_id"].values

# Pre-specified feature sets (ablation: rule vs bio-only vs embryo-only vs curated vs full)
FEAT_EMB_NUM = ["transferred_embryos", "has_top_gardner_flag",
                "is_d5_good_blast_flag", "is_d5_no_blast_flag"]
FEAT_EMB_CAT = ["day_of_embryo_transfer",
                "emb_g_p", "good_blast_cat", "best_stage"]

FEAT_CUR_NUM = [
    "age", "duration_of_infertility", "bmi", "primary_infertility",
    "afc", "amh_ng_ml", "cycle_no", "e2_per_large_follicle",
    "p4_on_trigger_day", "total_oocytes", "maturity_rate",
    "fertilization_rate_capped", "freeze_rate", "time_from_ivf_months",
    "et", "difficult_transfer", "fundus_distance_mm", "transferred_embryos",
    "has_top_gardner_flag", "is_d5_good_blast_flag", "is_d5_no_blast_flag",
]
FEAT_CUR_CAT = [
    "protocol", "stimulation", "day_of_embryo_transfer", "morphology",
    "emb_g_p", "good_blast_cat", "best_stage", "zone_cat", "sperm_category",
]


def make_prep(num_cols, cat_cols, scale_num=True):
    transformers = []
    if num_cols:
        steps = [("imp", SimpleImputer(strategy="median"))]
        if scale_num:
            steps.append(("scl", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers)


SEEDS = (42, 100, 2026, 7, 99)


def evaluate_model(name, clf_fn, num_cols, cat_cols, scale_num=True):
    X = df[num_cols + cat_cols].copy()
    tr_aucs, va_aucs, va_aps, va_briers, va_lls = [], [], [], [], []
    oof_reps = np.zeros((len(SEEDS), len(df)))

    for si, seed in enumerate(SEEDS):
        sgkf = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in sgkf.split(X, y, groups):
            pipe = Pipeline([
                ("prep", make_prep(num_cols, cat_cols, scale_num=scale_num)),
                ("clf", clf_fn(seed)),
            ])
            pipe.fit(X.iloc[tr_i], y[tr_i])
            p_tr = pipe.predict_proba(X.iloc[tr_i])[:, 1]
            p_va = pipe.predict_proba(X.iloc[va_i])[:, 1]
            oof_reps[si, va_i] = p_va

            tr_aucs.append(roc_auc_score(y[tr_i], p_tr))
            va_aucs.append(roc_auc_score(y[va_i], p_va))
            va_aps.append(average_precision_score(y[va_i], p_va))
            va_briers.append(brier_score_loss(y[va_i], p_va))
            va_lls.append(log_loss(y[va_i], np.clip(p_va, 1e-6, 1 - 1e-6)))

    return {
        "Model": name,
        "Train_AUC": round(np.mean(tr_aucs), 4),
        "Val_AUC": round(np.mean(va_aucs), 4),
        "Gap": round(np.mean(tr_aucs) - np.mean(va_aucs), 4),
        "PR_AUC": round(np.mean(va_aps), 4),
        "Brier": round(np.mean(va_briers), 4),
        "LogLoss": round(np.mean(va_lls), 4),
    }, oof_reps.mean(axis=0)


# Fit & save final pipelines after benchmarking
if __name__ == "__main__":
    specs = [
        ("Dummy (Prior)", lambda s: DummyClassifier(
            strategy="prior"), [], ["emb_g_p"], False),
        ("Rule: emb_g_p Only", lambda s: LogisticRegression(
            C=10.0, max_iter=500, random_state=s), [], ["emb_g_p"], False),
        ("Embryo+Stage LogReg (8f)", lambda s: LogisticRegression(C=0.3,
         max_iter=500, random_state=s), FEAT_EMB_NUM, FEAT_EMB_CAT, True),
        ("Curated Extra Trees (30f)", lambda s: ExtraTreesClassifier(n_estimators=150,
         max_depth=4, min_samples_leaf=5, random_state=s), FEAT_CUR_NUM, FEAT_CUR_CAT, False),
        ("Curated Random Forest (30f)", lambda s: RandomForestClassifier(n_estimators=150,
         max_depth=4, min_samples_leaf=5, random_state=s), FEAT_CUR_NUM, FEAT_CUR_CAT, False),
        ("Curated Gradient Boosting (30f)", lambda s: GradientBoostingClassifier(n_estimators=80, max_depth=2,
         learning_rate=0.05, subsample=0.8, min_samples_leaf=8, random_state=s), FEAT_CUR_NUM, FEAT_CUR_CAT, False),
    ]
    rows, oofs = [], {}
    for name, fn, nc, cc, sc in specs:
        res, oof = evaluate_model(name, fn, nc, cc, scale_num=sc)
        rows.append(res)
        oofs[name] = oof

    print(pd.DataFrame(rows).sort_values(
        "Val_AUC", ascending=False).to_string(index=False))

    # Persist deployable pipelines for Streamlit / Phase 6
    final_et = Pipeline([
        ("prep", make_prep(FEAT_CUR_NUM, FEAT_CUR_CAT, scale_num=False)),
        ("clf", ExtraTreesClassifier(n_estimators=300,
         max_depth=4, min_samples_leaf=5, random_state=42)),
    ]).fit(df[FEAT_CUR_NUM + FEAT_CUR_CAT], y)
    joblib.dump(final_et, OUT_MODEL_DIR / "model_extra_trees_curated.joblib")

    final_lr = Pipeline([
        ("prep", make_prep(FEAT_EMB_NUM, FEAT_EMB_CAT, scale_num=True)),
        ("clf", LogisticRegression(C=0.3, max_iter=500, random_state=42)),
    ]).fit(df[FEAT_EMB_NUM + FEAT_EMB_CAT], y)
    joblib.dump(final_lr, OUT_MODEL_DIR / "model_logreg_embryo_stage.joblib")
