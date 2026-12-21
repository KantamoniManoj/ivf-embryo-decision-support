import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

RAW_PATH = Path(
    "C:\\Users\\manoj\\OneDrive\\Desktop\\Garbha Analytics\\data\\Raw\\Reports and Dashboards Data2.xlsx")
OUT_PATH = Path(
    "C:\\Users\\manoj\\OneDrive\\Desktop\\Garbha Analytics\\data\\Processed\\data2_cleaned.csv")


def snake_case(col: str) -> str:
    col = col.strip().lower()
    col = re.sub(r"[^a-z0-9]+", "_", col)
    return col.strip("_")


def parse_sum_ints(val):
    """Parse plain integers or mixed Husband/Donor counts like '13H, 8D' -> 21."""
    if pd.isna(val):
        return np.nan
    nums = re.findall(r"\d+", str(val))
    return float(sum(int(n) for n in nums)) if nums else np.nan


def parse_mixed_flag(val) -> int:
    """Return 1 if cell contains letters (e.g., '7 D, 2 H'), else 0."""
    return 0 if pd.isna(val) else int(bool(re.search(r"[a-zA-Z]", str(val))))


def parse_sperm_category(val) -> str:
    s = str(val).strip().lower()
    if s == "n":
        return "normozoospermia"
    if "donor" in s:
        return "donor"
    if any(k in s for k in ["pesa", "tesa", "tese"]):
        return "surgical_retrieval"
    if "retro" in s:
        return "retrograde"
    if "h" in s and "d" in s:
        return "mixed_husband_donor"
    # Negative lookahead (?![a-z]) avoids matching 'm' inside 'motile'
    m = re.search(r"(\d+(?:\.\d+)?)\s*m(?![a-z])", s)
    if m:
        return "oligo_moderate_ge5m" if float(m.group(1)) >= 5.0 else "oligo_severe_lt5m"
    if "motile" in s:
        return "crypto_few_motile"
    return "other"


def extract_best_stage(text) -> str:
    """Extract highest developmental stage present in the transferred embryo note."""
    s = str(text).strip().lower().replace("morulla", "morula")
    if re.search(r"hatch|\b[56]\s?[abc]{2}\b", s):
        return "hatching_blast"
    if re.search(r"fully expand|expanded|\b[34]\s?[abc]{2}\b", s):
        return "expanded_or_full_blast"
    if re.search(r"expanding|\b2\s?[abc]{2}\b", s):
        return "expanding_blast"
    if re.search(r"early blast|\b1\s?[abc]{2}\b", s):
        return "early_blast"
    if "cavitating morul" in s:
        return "cavitating_morula"
    if "compacting" in s or "morul" in s:
        return "compacting_or_morula"
    if re.search(r"\b\d+\s*i{1,3}\b", s):
        return "cleavage_stage"
    return "other"


def extract_top_gardner_flag(text) -> int:
    """1 if note includes an expanded/hatching top-tier Gardner grade (3-6 AA/AB/BA)."""
    return int(bool(re.search(r"\b[3-6]\s?(?:aa|ab|ba)\b", str(text).strip().lower())))


def standardize_cause(val) -> str:
    mapping = {
        "unexplained": "unexplained",
        "severe oat": "severe_oat",
        "endometriosis": "endometriosis",
        "pcos": "pcos",
        "tubal": "tubal",
        "azoospermia": "azoospermia",
        "combined": "combined",
        "uterine": "uterine",
        "retrograde ejac": "other_male",
        "endometriosis, severe oat": "combined",
        "pcos, azoospermia": "combined",
        "hypogonadotropic hypogonadism": "other_female",
        "fibroid/adenomyosis": "uterine",
    }
    return mapping.get(str(val).strip().lower(), "other")


def main():
    xls = pd.ExcelFile(RAW_PATH)
    df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
    df.columns = [snake_case(c) for c in df.columns]

    # 1. Anonymise clinic ID for StratifiedGroupKFold
    unique_fc = pd.Index(df["fc_no"].astype(str).str.strip().unique())
    fc_to_pid = {fc: f"P{i + 1:03d}" for i, fc in enumerate(unique_fc)}
    df["patient_group_id"] = df["fc_no"].astype(str).str.strip().map(fc_to_pid)

    # 2. Parse mixed Husband/Donor numeric columns
    df["mixed_gamete_flag"] = (
        df["2pn_no"].apply(parse_mixed_flag)
        | df["embryos_formed"].apply(parse_mixed_flag)
        | df["no_of_embryos_frozen"].apply(parse_mixed_flag)
    )
    df["pn2_count"] = df["2pn_no"].apply(parse_sum_ints)
    df["embryos_formed_count"] = df["embryos_formed"].apply(parse_sum_ints)
    df["embryos_frozen_count"] = df["no_of_embryos_frozen"].apply(
        parse_sum_ints)

    # 3. Standardize text casing & whitespace
    df["male_female_combined"] = df["male_female_combined"].astype(
        str).str.strip().str.upper()
    df["cause_clean"] = df["cause"].astype(str).str.strip().str.lower()
    df["cause_grouped"] = df["cause_clean"].apply(standardize_cause)
    df["protocol"] = df["protocol"].astype(str).str.strip().str.lower()
    df["stimulation"] = df["stimulation"].astype(
        str).str.strip().str.upper().str.replace(" ", "_")
    df["trigger"] = df["trigger"].astype(str).str.strip().str.lower()
    df["endo_prep"] = df["endo_prep"].astype(
        str).str.strip().str.lower().str.replace(" ", "_")
    df["morphology"] = df["morphology"].astype(str).str.strip().str.upper()
    df["day_of_embryo_transfer"] = df["day_of_embryo_transfer"].astype(
        str).str.strip().str.upper()
    df["emb_g_p"] = df["emb_g_p"].astype(str).str.strip().str.lower()

    # 4. Prevent models from treating category codes as ordinal numbers
    df["zone_cat"] = "zone_" + df["zone"].astype(int).astype(str)
    assert (df.loc[df["good_blast"].isna(), "blast_y_n"] == 0).all()
    df["good_blast_missing_flag"] = df["good_blast"].isna().astype(int)
    df["good_blast_cat"] = df["good_blast"].fillna(0).astype(int).map({
        0: "no_or_other_blast",
        1: "good_blast_code1",
        2: "suboptimal_blast_code2",
    })

    # 5. Free-text feature engineering + inter-field discrepancy flag
    df["best_stage"] = df["embryos"].apply(extract_best_stage)
    df["has_top_gardner_flag"] = df["embryos"].apply(extract_top_gardner_flag)
    df["sperm_category"] = df["sperm"].apply(parse_sperm_category)
    df["grading_mismatch_flag"] = (
        ((df["blast_y_n"] == 0) & df["best_stage"].isin(
            ["expanded_or_full_blast", "hatching_blast",
                "expanding_blast", "early_blast"]
        ))
        | ((df["good_blast"] == 1) & (df["emb_g_p"] == "p"))
    ).astype(int)

    # 6. Domain IVF efficiency ratios (safe division + biological edge-case handling)
    df["maturity_rate"] = df["m2_oocytes"] / \
        df["total_oocytes"].replace(0, np.nan)
    df["fertilization_rate"] = df["pn2_count"] / \
        df["m2_oocytes"].replace(0, np.nan)
    df["fertilization_rate_capped"] = df["fertilization_rate"].clip(upper=1.0)
    df["fert_gt_m2_flag"] = (df["pn2_count"] > df["m2_oocytes"]).astype(int)
    df["fert_per_total_oocyte"] = df["pn2_count"] / \
        df["total_oocytes"].replace(0, np.nan)
    df["embryo_conversion_rate"] = df["embryos_formed_count"] / \
        df["pn2_count"].replace(0, np.nan)
    df["freeze_rate"] = df["embryos_frozen_count"] / \
        df["embryos_formed_count"].replace(0, np.nan)
    df["afc_per_age"] = df["afc"] / df["age"]
    df["e2_per_large_follicle"] = df["e2_on_trigger_day"] / \
        df["large_follicles"].replace(0, np.nan)
    df["optimal_et_7_to_9_flag"] = df["et"].between(
        7.0, 9.0, inclusive="both").astype(int)
    df["is_d5_good_blast_flag"] = (
        (df["day_of_embryo_transfer"] == "D5")
        & df["best_stage"].isin(["expanded_or_full_blast", "hatching_blast"])
    ).astype(int)
    df["is_d5_no_blast_flag"] = (
        (df["day_of_embryo_transfer"] == "D5") & (df["blast_y_n"] == 0)
    ).astype(int)

    # 7. Drop raw ID, 8 leakage columns, high-null SER, ambiguous Remain set, replaced raw cols
    drop_cols = [
        "fc_no",
        "result", "biochemical", "ectopic", "twin", "triplet", "miscarriage", "ongoing", "remark",
        "ser", "remain_set",
        "2pn_no", "embryos_formed", "no_of_embryos_frozen",
        "cause", "sperm", "embryos", "zone", "good_blast",
    ]
    clean_df = df.drop(columns=drop_cols).copy()

    meta_cols = ["patient_group_id", "cycle_no"]
    target_col = ["clinical_preg"]
    feature_cols = [
        c for c in clean_df.columns if c not in meta_cols + target_col]
    clean_df = clean_df[meta_cols + feature_cols + target_col]

    # Automated quality assertions
    assert clean_df.isna().sum().sum() == 0, "Unexpected nulls remain!"
    assert clean_df["patient_group_id"].nunique() == 170
    assert (clean_df["fert_per_total_oocyte"] <= 1.0).all()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(
        f"Saved {OUT_PATH} -> {clean_df.shape[0]} rows x {clean_df.shape[1]} cols")


if __name__ == "__main__":
    main()
