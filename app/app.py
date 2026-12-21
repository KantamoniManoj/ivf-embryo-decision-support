from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IVF Embryo Decision Support", layout="wide")
st.title("IVF Embryo Selection & ROI Decision Support")
st.caption("CRISP-DM Pilot — Embryo+Stage LogReg L2 (8 features) | Research prototype, not a clinical diagnostic tool")

MODEL_PATH = Path("models/model_logreg_embryo_stage.joblib")
ROI_PATH = Path("data/processed/phase6_roi_logreg.csv")
OOF_PATH = Path("data/processed/data2_oof_predictions.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(path: Path):
    return pd.read_csv(path)


tab1, tab2, tab3 = st.tabs(
    ["1. Embryo Scorer", "2. ROI Threshold Simulator", "3. Triage Cohorts"])

with tab1:
    st.subheader("Pre-Transfer Implantation Probability Estimator")
    if not MODEL_PATH.exists():
        st.warning(
            "Run `python src/train.py` first to generate `models/model_logreg_embryo_stage.joblib`.")
    else:
        pipe = load_model()
        c1, c2 = st.columns(2)
        with c1:
            day = st.selectbox("Day of Embryo Transfer", ["D5", "D3", "D4"])
            emb_gp = st.selectbox("Overall Batch Grade (emb_g_p)", ["g", "p"],
                                  format_func=lambda x: "Good ('g')" if x == "g" else "Poor ('p')")
            good_blast = st.selectbox(
                "Blastocyst Quality Code (categorical, not a count)",
                ["good_blast_code1", "suboptimal_blast_code2", "no_or_other_blast"],
            )
            best_stage = st.selectbox(
                "Most Advanced Stage in Batch",
                [
                    "expanded_or_full_blast", "hatching_blast", "expanding_blast",
                    "early_blast", "cavitating_morula", "compacting_or_morula", "cleavage_stage",
                ],
            )
        with c2:
            tx_n = st.slider("Number of Embryos Transferred", 1, 3, 2)
            top_gardner = st.checkbox(
                "Includes Top Gardner Grade (3–6 AA/AB/BA)")
            is_d5_good = int(day == "D5" and best_stage in {
                             "expanded_or_full_blast", "hatching_blast"})
            is_d5_no_blast = int(
                day == "D5" and best_stage in {
                    "cavitating_morula", "compacting_or_morula", "cleavage_stage"}
            )
            st.info(
                f"Derived flags → D5 Good Blast: **{is_d5_good}** | D5 Arrested/No Blast: **{is_d5_no_blast}**")

        input_row = pd.DataFrame([{
            "transferred_embryos": tx_n,
            "has_top_gardner_flag": int(top_gardner),
            "is_d5_good_blast_flag": is_d5_good,
            "is_d5_no_blast_flag": is_d5_no_blast,
            "day_of_embryo_transfer": day,
            "emb_g_p": emb_gp,
            "good_blast_cat": good_blast,
            "best_stage": best_stage,
        }])

        prob = float(pipe.predict_proba(input_row)[0, 1])
        st.metric("Estimated Clinical Pregnancy Probability",
                  f"{prob * 100:.1f}%")
        if prob >= 0.40:
            st.success(
                "Tier 1 — Priority Transfer (historical OOF tier rate: ~48.6%)")
        elif prob >= 0.25:
            st.warning(
                "Tier 2 — Standard / Patient Counselling (historical OOF tier rate: ~38.2%)")
        else:
            st.error(
                "Tier 3 — Deprioritise / Specialist Review (historical OOF tier rate: ~12.5%)")

with tab2:
    st.subheader(
        "Interactive Cost-Saving vs Clinical Safety Simulator (OOF, n=190)")
    roi_df = load_csv(ROI_PATH)
    c1, c2 = st.columns(2)
    th = c1.slider("Probability Cutoff Threshold", 0.15, 0.50, 0.25, 0.01)
    var_cost_inr = c2.number_input(
        "Assumed Variable Lab/Transfer Cost per Attempt (₹)",
        min_value=5000, max_value=200000, value=25000, step=5000,
    )
    annual_cycles = st.number_input(
        "Clinic Annual Transfer Volume (cycles)", 100, 10000, 500, 50)

    row = roi_df.iloc[(roi_df["Threshold"] - th).abs().argsort()[:1]].iloc[0]
    est_savings_lakhs = (row["Cycle_Cut_%"] / 100.0) * \
        annual_cycles * var_cost_inr / 100000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clinical Pregnancy Rate",
              f"{row['Success_Rate_%']:.1f}%", f"+{row['Rel_Lift_%']:.1f}% rel.")
    m2.metric("Low-Prob. Cycles Cut",
              f"{row['Cycle_Cut_%']:.1f}%", f"{int(row['Skipped_n'])}/190 cycles")
    m3.metric("Missed Pregnancies (FN)",
              f"{int(row['FN_Missed'])}/68", f"{row['Missed_%']:.1f}% lost")
    m4.metric("Illustrative Annual Savings",
              f"₹{est_savings_lakhs:.1f} L", "Editable assumption")

    st.line_chart(roi_df.set_index("Threshold")[
                  ["Success_Rate_%", "Cycle_Cut_%", "Missed_%"]])

with tab3:
    st.subheader("Out-of-Fold Triage Distribution")
    oof_df = load_csv(OOF_PATH)
    oof_df["Tier"] = pd.cut(
        oof_df["prob_emb_only_lr"],
        bins=[-0.01, 0.25, 0.40, 1.01],
        labels=["Tier 3 (<0.25)", "Tier 2 (0.25–0.40)", "Tier 1 (≥0.40)"],
    )
    summary = oof_df.groupby("Tier", observed=False)["clinical_preg"].agg(
        Cycles="count", Pregnancies="sum", Success_Rate=lambda s: round(s.mean() * 100, 1)
    )
    st.dataframe(summary, use_container_width=True)
    st.caption(
        "All metrics are out-of-fold estimates from a single 190-cycle cohort; re-calibrate before clinical use.")
