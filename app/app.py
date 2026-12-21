from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------
# Page Config & Subtle Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="IVF Embryo Decision Support",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #F4F7FA;
        border: 1px solid #DDE6EE;
        border-radius: 10px;
        padding: 12px 14px;
    }
    .tier-badge {
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 600;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------
# ---------------------------------------------------------
# Paths & Constants (portable for Windows & Streamlit Cloud)
# ---------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent if APP_DIR.name.lower() == "app" else APP_DIR

MODEL_PATH = BASE_DIR / "models" / "model_logreg_embryo_stage.joblib"
CLEAN_PATH = BASE_DIR / "data" / "processed" / "data2_cleaned.csv"
ROI_PATH = BASE_DIR / "data" / "processed" / "phase6_roi_logreg.csv"
OOF_PATH = BASE_DIR / "data" / "processed" / "data2_oof_predictions.csv"
FEAT_EMB_NUM = [
    "transferred_embryos",
    "has_top_gardner_flag",
    "is_d5_good_blast_flag",
    "is_d5_no_blast_flag",
]
FEAT_EMB_CAT = [
    "day_of_embryo_transfer",
    "emb_g_p",
    "good_blast_cat",
    "best_stage",
]
ALL_STAGES = [
    "expanded_or_full_blast",
    "hatching_blast",
    "expanding_blast",
    "early_blast",
    "cavitating_morula",
    "compacting_or_morula",
    "cleavage_stage",
]
STAGE_LABELS = {
    "expanded_or_full_blast": "Expanded / Full Blast (e.g., 4AA, 3BC)",
    "hatching_blast": "Hatching Blast",
    "expanding_blast": "Expanding Blast (e.g., 2AA)",
    "early_blast": "Early Blast (e.g., 1AB)",
    "cavitating_morula": "Cavitating Morula",
    "compacting_or_morula": "Compacting / Morula",
    "cleavage_stage": "Cleavage Stage (e.g., 8I)",
}
GB_LABELS = {
    "good_blast_code1": "Good Blast (Code 1)",
    "suboptimal_blast_code2": "Sub-optimal Blast (Code 2)",
    "no_or_other_blast": "No Blast / D3–D4 (Code 0)",
}

PRESETS = {
    "Top D5 Blast (4AA × 2)": {
        "day": "D5", "gp": "g", "gb": "good_blast_code1",
        "stage": "expanded_or_full_blast", "tx": 2, "gardner": True,
    },
    "Borderline D5 Sub-optimal (× 2)": {
        "day": "D5", "gp": "p", "gb": "suboptimal_blast_code2",
        "stage": "expanding_blast", "tx": 2, "gardner": False,
    },
    "Arrested D5 Single (Morula)": {
        "day": "D5", "gp": "p", "gb": "no_or_other_blast",
        "stage": "compacting_or_morula", "tx": 1, "gardner": False,
    },
}


# ---------------------------------------------------------
# Data & Model Loaders
# ---------------------------------------------------------
@st.cache_resource
def load_or_fit_model():
    """Load saved pipeline; fall back to fitting from data2_cleaned.csv if missing."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "Loaded saved joblib model"
        except Exception:
            pass
    if not CLEAN_PATH.exists():
        return None, "Missing both model file and data2_cleaned.csv"
    df_c = pd.read_csv(CLEAN_PATH)
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
        ]), FEAT_EMB_NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), FEAT_EMB_CAT),
    ])
    pipe = Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(C=0.3, max_iter=500, random_state=42)),
    ])
    pipe.fit(df_c[FEAT_EMB_NUM + FEAT_EMB_CAT], df_c["clinical_preg"].values)
    return pipe, "Trained cleanly from data2_cleaned.csv (cloud-safe fallback)"


@st.cache_data
def load_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def build_feature_row(day: str, gp: str, gb: str, stage: str, tx: int, gardner: bool):
    is_d5_good = int(day == "D5" and stage in {
                     "expanded_or_full_blast", "hatching_blast"})
    is_d5_no_blast = int(day == "D5" and stage in {
                         "cavitating_morula", "compacting_or_morula", "cleavage_stage"})
    return pd.DataFrame([{
        "transferred_embryos": tx,
        "has_top_gardner_flag": int(gardner),
        "is_d5_good_blast_flag": is_d5_good,
        "is_d5_no_blast_flag": is_d5_no_blast,
        "day_of_embryo_transfer": day,
        "emb_g_p": gp,
        "good_blast_cat": gb,
        "best_stage": stage,
    }])


def explain_prediction(pipe, row_df: pd.DataFrame):
    """Exact per-feature log-odds contribution: intercept + sum == logit(prob)."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    x_trans = prep.transform(row_df)[0]
    ohe_names = list(
        prep.named_transformers_[
            "cat"].named_steps["ohe"].get_feature_names_out(FEAT_EMB_CAT)
    )
    raw_names = FEAT_EMB_NUM + ohe_names
    contribs = x_trans * clf.coef_[0]
    active = pd.DataFrame({"Feature": raw_names, "LogOdds": contribs})
    active = active[active["LogOdds"].abs() > 0.005].copy()
    active["Label"] = (
        active["Feature"]
        .str.replace("day_of_embryo_transfer_", "Transfer Day: ", regex=False)
        .str.replace("emb_g_p_", "Batch Grade: ", regex=False)
        .str.replace("good_blast_cat_", "Blast Code: ", regex=False)
        .str.replace("best_stage_", "Stage: ", regex=False)
        .str.replace("_", " ", regex=False)
    )
    active["Direction"] = np.where(
        active["LogOdds"] >= 0, "Pushes Up", "Pushes Down")
    return active.sort_values("LogOdds"), float(clf.intercept_[0])


def make_gauge(prob_pct: float, title: str):
    color = "#1E8449" if prob_pct >= 40 else (
        "#D68910" if prob_pct >= 25 else "#C0392B")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 36, "color": color}},
        title={"text": title, "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": color, "thickness": 0.28},
            "steps": [
                {"range": [0, 25], "color": "#FADBD8"},
                {"range": [25, 40], "color": "#FCF3CF"},
                {"range": [40, 100], "color": "#D4EFDF"},
            ],
            "threshold": {"line": {"color": "#1B2631", "width": 3}, "value": 35.8},
        },
    ))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def tier_banner(prob: float):
    if prob >= 0.40:
        st.markdown(
            '<div class="tier-badge" style="background:#D4EFDF;color:#145A32;">'
            'Tier 1 — Priority Transfer (OOF historical rate: 48.6%, 36/74 cycles)</div>',
            unsafe_allow_html=True,
        )
    elif prob >= 0.25:
        st.markdown(
            '<div class="tier-badge" style="background:#FCF3CF;color:#7D6608;">'
            'Tier 2 — Standard / Patient Counselling (OOF historical rate: 38.2%, 26/68 cycles)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="tier-badge" style="background:#FADBD8;color:#78281F;">'
            'Tier 3 — Deprioritise / Specialist Review (OOF historical rate: 12.5%, 6/48 cycles)</div>',
            unsafe_allow_html=True,
        )


def apply_preset(preset_name: str):
    p = PRESETS[preset_name]
    st.session_state["a_day"] = p["day"]
    st.session_state["a_gp"] = p["gp"]
    st.session_state["a_gb"] = p["gb"]
    st.session_state["a_stage"] = p["stage"]
    st.session_state["a_tx"] = p["tx"]
    st.session_state["a_gardner"] = p["gardner"]


# Initialize default session state for Candidate A
if "a_day" not in st.session_state:
    apply_preset("Top D5 Blast (4AA × 2)")

# ---------------------------------------------------------
# Sidebar & Header
# ---------------------------------------------------------
pipe, model_status = load_or_fit_model()
roi_df = load_csv(ROI_PATH)
oof_df = load_csv(OOF_PATH)

with st.sidebar:
    st.header("🧬 Project Context")
    st.caption(
        "**Client Cohort:** `Data2` (190 IVF cycles, 170 unique patients)\n\n"
        "**Baseline Rate:** 35.8% (68/190)\n\n"
        "**Pilot Model:** 8-feature L2 Logistic Regression (Val AUC: 0.695 | Overfit Gap: 0.041)\n\n"
        f"**Model Source:** {model_status}"
    )
    st.divider()
    st.warning(
        "Research & portfolio prototype only. Do not use for real clinical diagnosis or treatment decisions.")

st.title("IVF Embryo Selection & ROI Decision Studio")
st.caption("CRISP-DM End-to-End Prototype • Probability ranking, exact feature attribution, and threshold ROI simulation")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live Embryo Scorer",
    "2. Compare Batch A vs B",
    "3. ROI Threshold Simulator",
    "4. Cohort & Model Explorer",
])

# ---------------------------------------------------------
# TAB 1: Live Single Scorer + Gauge + Exact Factor Chart
# ---------------------------------------------------------
with tab1:
    st.subheader("Quick Sample Scenarios")
    pcols = st.columns(3)
    for col, pname in zip(pcols, PRESETS.keys()):
        col.button(pname, on_click=apply_preset, args=(
            pname,), use_container_width=True)

    if pipe is None:
        st.error(model_status)
    else:
        left, right = st.columns([1.05, 1.35], gap="large")
        with left:
            st.markdown("#### Embryo Transfer Parameters")
            day = st.selectbox("Day of Embryo Transfer", [
                               "D5", "D3", "D4"], key="a_day")
            gp = st.radio(
                "Overall Batch Grade (`emb_g_p`)",
                ["g", "p"],
                format_func=lambda x: "Good ('g')" if x == "g" else "Poor ('p')",
                horizontal=True,
                key="a_gp",
            )
            gb = st.selectbox(
                "Blastocyst Code (categorical, not a count)",
                list(GB_LABELS.keys()),
                format_func=lambda x: GB_LABELS[x],
                key="a_gb",
            )
            stage = st.selectbox(
                "Most Advanced Stage in Batch",
                ALL_STAGES,
                format_func=lambda x: STAGE_LABELS[x],
                key="a_stage",
            )
            tx = st.slider("Number of Embryos Transferred", 1, 3, key="a_tx")
            gardner = st.checkbox(
                "Includes Top Gardner Grade (3–6 AA/AB/BA)", key="a_gardner")

            row_a = build_feature_row(day, gp, gb, stage, tx, gardner)
            st.caption(
                f"Auto-derived flags → D5 Good Blast: **{int(row_a['is_d5_good_blast_flag'].iloc[0])}** "
                f"| D5 No Blast: **{int(row_a['is_d5_no_blast_flag'].iloc[0])}**"
            )

        with right:
            prob_a = float(pipe.predict_proba(row_a)[0, 1])
            st.plotly_chart(make_gauge(
                prob_a * 100, "Estimated Clinical Pregnancy Probability"), use_container_width=True)
            tier_banner(prob_a)

            contrib_df, intercept = explain_prediction(pipe, row_a)
            fig_c = px.bar(
                contrib_df,
                x="LogOdds",
                y="Label",
                color="Direction",
                orientation="h",
                color_discrete_map={"Pushes Up": "#1E8449",
                                    "Pushes Down": "#C0392B"},
                title=f"Why This Score? Exact Log-Odds Contributions (base intercept = {intercept:.2f})",
            )
            fig_c.update_layout(height=310, yaxis_title="",
                                xaxis_title="Log-Odds Contribution", legend_title="")
            st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: Side-by-Side Candidate A vs Candidate B
# ---------------------------------------------------------
with tab2:
    st.subheader(
        "Side-by-Side Comparison: Which Embryo Batch to Transfer First?")
    if pipe is None:
        st.error(model_status)
    else:
        ca, cb = st.columns(2, gap="large")
        with ca:
            st.markdown("### Candidate A")
            a2_day = st.selectbox(
                "Day (A)", ["D5", "D3", "D4"], index=0, key="cmp_a_day")
            a2_gp = st.radio(
                "Grade (A)", ["g", "p"], index=0, horizontal=True, key="cmp_a_gp")
            a2_gb = st.selectbox("Blast Code (A)", list(
                GB_LABELS.keys()), index=0, format_func=lambda x: GB_LABELS[x], key="cmp_a_gb")
            a2_stage = st.selectbox("Stage (A)", ALL_STAGES, index=0,
                                    format_func=lambda x: STAGE_LABELS[x], key="cmp_a_stage")
            a2_tx = st.slider("Embryos Transferred (A)",
                              1, 3, 2, key="cmp_a_tx")
            a2_gar = st.checkbox(
                "Top Gardner 3–6 AA/AB/BA (A)", value=True, key="cmp_a_gar")
            pa = float(pipe.predict_proba(build_feature_row(
                a2_day, a2_gp, a2_gb, a2_stage, a2_tx, a2_gar))[0, 1])

        with cb:
            st.markdown("### Candidate B")
            b2_day = st.selectbox(
                "Day (B)", ["D5", "D3", "D4"], index=0, key="cmp_b_day")
            b2_gp = st.radio(
                "Grade (B)", ["g", "p"], index=1, horizontal=True, key="cmp_b_gp")
            b2_gb = st.selectbox("Blast Code (B)", list(
                GB_LABELS.keys()), index=1, format_func=lambda x: GB_LABELS[x], key="cmp_b_gb")
            b2_stage = st.selectbox("Stage (B)", ALL_STAGES, index=2,
                                    format_func=lambda x: STAGE_LABELS[x], key="cmp_b_stage")
            b2_tx = st.slider("Embryos Transferred (B)",
                              1, 3, 2, key="cmp_b_tx")
            b2_gar = st.checkbox(
                "Top Gardner 3–6 AA/AB/BA (B)", value=False, key="cmp_b_gar")
            pb = float(pipe.predict_proba(build_feature_row(
                b2_day, b2_gp, b2_gb, b2_stage, b2_tx, b2_gar))[0, 1])

        st.divider()
        diff_pp = (pa - pb) * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Candidate A", f"{pa * 100:.1f}%")
        m2.metric("Candidate B", f"{pb * 100:.1f}%")
        winner = "Candidate A" if pa > pb else (
            "Candidate B" if pb > pa else "Tie")
        m3.metric("Recommended Priority", winner, f"{abs(diff_pp):.1f} pp gap")

        fig_cmp = go.Figure(go.Bar(
            x=["Candidate A", "Baseline (Data2)", "Candidate B"],
            y=[pa * 100, 35.8, pb * 100],
            text=[f"{pa*100:.1f}%", "35.8%", f"{pb*100:.1f}%"],
            textposition="outside",
            marker_color=["#1E8449", "#7F8C8D", "#2E86C1"],
        ))
        fig_cmp.update_layout(
            yaxis_range=[0, 100], yaxis_title="Estimated Probability (%)", height=320)
        st.plotly_chart(fig_cmp, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: Interactive ROI Threshold Simulator
# ---------------------------------------------------------
with tab3:
    st.subheader("Business ROI vs Clinical Safety Simulator (OOF, n = 190)")
    if roi_df is None:
        st.warning(
            "Place `phase6_roi_logreg.csv` inside `data/processed/` (if downloaded as `phase6_roi_logreg_export.csv`, rename it).")
    else:
        c1, c2, c3 = st.columns(3)
        th = c1.slider("Probability Cutoff Threshold", 0.15, 0.50, 0.25, 0.01)
        var_cost = c2.number_input(
            "Variable Lab/Transfer Cost (₹)", 5000, 200000, 25000, 5000)
        annual_cycles = c3.number_input(
            "Annual Clinic Transfer Volume", 100, 10000, 500, 50)

        row = roi_df.iloc[(roi_df["Threshold"] -
                           th).abs().argsort()[:1]].iloc[0]
        est_lakhs = (row["Cycle_Cut_%"] / 100.0) * \
            annual_cycles * var_cost / 100000.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clinical Pregnancy Rate",
                  f"{row['Success_Rate_%']:.1f}%", f"+{row['Rel_Lift_%']:.1f}% rel.")
        k2.metric("Low-Prob. Cycles Cut",
                  f"{row['Cycle_Cut_%']:.1f}%", f"{int(row['Skipped_n'])}/190 skipped")
        k3.metric("Missed Pregnancies (FN)",
                  f"{int(row['FN_Missed'])}/68", f"{row['Missed_%']:.1f}% lost")
        k4.metric("Illustrative Annual Savings",
                  f"₹{est_lakhs:.1f} L", "Editable assumption")

        g1, g2 = st.columns(2)
        with g1:
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(
                x=roi_df["Cycle_Cut_%"], y=roi_df["Success_Rate_%"],
                mode="lines+markers", name="LogReg 8f Frontier",
                customdata=roi_df[["Threshold", "Missed_%"]],
                hovertemplate="Cut: %{x:.1f}%<br>Rate: %{y:.1f}%<br>th=%{customdata[0]:.2f}<br>Missed: %{customdata[1]:.1f}%<extra></extra>",
                line=dict(color="#2E86C1", width=2.5),
            ))
            fig_f.add_trace(go.Scatter(
                x=[row["Cycle_Cut_%"]], y=[row["Success_Rate_%"]],
                mode="markers", name=f"Selected (th={row['Threshold']:.2f})",
                marker=dict(size=14, color="#C0392B",
                            line=dict(color="white", width=2)),
            ))
            fig_f.add_vline(x=25, line_dash="dash",
                            line_color="#117A65", annotation_text="25% Cut")
            fig_f.add_hline(y=35.8 * 1.10, line_dash="dash",
                            line_color="#C0392B", annotation_text="+10% Rel. Lift")
            fig_f.update_layout(
                title="Success Rate vs Cycle/Cost Cut",
                xaxis_title="Cycles Cut (%)", yaxis_title="Success Rate (%)", height=360,
            )
            st.plotly_chart(fig_f, use_container_width=True)

        with g2:
            fig_s = px.line(
                roi_df, x="Threshold", y=["Success_Rate_%", "Cycle_Cut_%", "Missed_%"],
                title="Threshold Trade-off Curves",
                labels={"value": "Percentage (%)", "variable": "Metric"},
            )
            fig_s.add_vline(x=th, line_dash="dash", line_color="#1B2631")
            fig_s.update_layout(height=360)
            st.plotly_chart(fig_s, use_container_width=True)

        st.download_button(
            "Download Selected Threshold Policy (CSV)",
            data=pd.DataFrame([row]).to_csv(index=False).encode("utf-8"),
            file_name=f"ivf_policy_th_{row['Threshold']:.2f}.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------
# TAB 4: Cohort Explorer & OOF Triage
# ---------------------------------------------------------
with tab4:
    st.subheader("Out-of-Fold Cohort Explorer (Data2, n = 190)")
    if oof_df is None:
        st.warning("Place `data2_oof_predictions.csv` inside `data/processed/`.")
    else:
        f1, f2, f3 = st.columns(3)
        sel_days = f1.multiselect("Transfer Day", sorted(oof_df["day_of_embryo_transfer"].unique(
        )), default=sorted(oof_df["day_of_embryo_transfer"].unique()))
        sel_gp = f2.multiselect("Manual Grade (`emb_g_p`)", [
                                "g", "p"], default=["g", "p"])
        sel_tx = f3.multiselect("Embryos Transferred", [
                                1, 2, 3], default=[1, 2, 3])

        filt = oof_df[
            oof_df["day_of_embryo_transfer"].isin(sel_days)
            & oof_df["emb_g_p"].isin(sel_gp)
            & oof_df["transferred_embryos"].isin(sel_tx)
        ].copy()

        if filt.empty:
            st.info("No cycles match those filters.")
        else:
            filt["Tier"] = pd.cut(
                filt["prob_emb_only_lr"],
                bins=[-0.01, 0.25, 0.40, 1.01],
                right=False,
                labels=["Tier 3 (<0.25)", "Tier 2 (0.25–0.40)",
                        "Tier 1 (≥0.40)"],
            )
            c_left, c_right = st.columns([1.2, 1])
            with c_left:
                fig_h = px.histogram(
                    filt, x="prob_emb_only_lr", color=filt["clinical_preg"].map({0: "No Preg (0)", 1: "Clinical Preg (1)"}),
                    nbins=16, barmode="overlay", opacity=0.72,
                    color_discrete_map={
                        "No Preg (0)": "#C0392B", "Clinical Preg (1)": "#1E8449"},
                    title=f"OOF Probability Distribution (n = {len(filt)} cycles)",
                    labels={
                        "prob_emb_only_lr": "Predicted Probability (LogReg 8f)", "color": "Actual Outcome"},
                )
                fig_h.add_vline(x=0.25, line_dash="dash", line_color="#1B2631")
                fig_h.add_vline(x=0.40, line_dash="dash", line_color="#1E8449")
                st.plotly_chart(fig_h, use_container_width=True)

            with c_right:
                summary = filt.groupby("Tier", observed=False)["clinical_preg"].agg(
                    Cycles="count",
                    Pregnancies="sum",
                    Success_Rate=lambda s: round(
                        s.mean() * 100, 1) if len(s) else 0.0,
                ).reset_index()
                st.markdown("#### Triage Summary (Filtered)")
                st.dataframe(summary, use_container_width=True,
                             hide_index=True)

                fig_m = px.scatter(
                    filt, x="prob_emb_only_lr", y="prob_extra_trees",
                    color=filt["clinical_preg"].map(
                        {0: "No Preg", 1: "Clinical Preg"}),
                    color_discrete_map={
                        "No Preg": "#C0392B", "Clinical Preg": "#1E8449"},
                    title="Pilot (LogReg 8f) vs Challenger (Extra Trees 30f)",
                    labels={"prob_emb_only_lr": "LogReg 8f",
                            "prob_extra_trees": "Extra Trees 30f"},
                    height=260,
                )
                st.plotly_chart(fig_m, use_container_width=True)
