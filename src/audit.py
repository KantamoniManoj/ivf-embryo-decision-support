import warnings
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def audit_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, column-level quality audit table."""
    rows = []
    for col in df.columns:
        s = df[col]
        text_flags = ""

        if s.dtype == "object":
            non_null = s.dropna().astype(str)
            n_ws = int((non_null != non_null.str.strip()).sum())
            raw_u = non_null.nunique()
            clean_u = non_null.str.strip().str.lower().nunique()

            flags = []
            if n_ws > 0:
                flags.append(f"whitespace:{n_ws}")
            if clean_u < raw_u:
                flags.append(f"case/ws:{raw_u}->{clean_u}")
            text_flags = ", ".join(flags)
            summary = ", ".join(non_null.unique()[:3])
        else:
            summary = f"min={s.min()}, med={s.median()}, max={s.max()}"

        rows.append({
            "Column": col,
            "Dtype": str(s.dtype),
            "Nulls": int(s.isna().sum()),
            "Null_%": round(s.isna().mean() * 100, 1),
            "Unique": int(s.nunique(dropna=True)),
            "Range_or_Samples": summary[:50],
            "Text_Flags": text_flags,
        })
    return pd.DataFrame(rows)


# Run deep audit on Data2
xls = pd.ExcelFile("C:\\Users\\manoj\\OneDrive\\Desktop\\Garbha Analytics\\Data\\DATA\\Raw\\Reports and Dashboards Data2.xlsx")
d2 = pd.read_excel(xls, sheet_name=xls.sheet_names[0])

print(f"Shape: {d2.shape} | Exact duplicates: {d2.duplicated().sum()}")
print(f"Unique patients (Fc no): {d2['Fc no'].nunique()} / {len(d2)}")
audit_d2 = audit_dataframe(d2)
print(audit_d2.to_string(index=False))

# Check numeric-looking object columns for hidden text
for col in ["2PN no", "Embryos formed", "No of embryos frozen", "Remain set"]:
    num = pd.to_numeric(d2[col], errors="coerce")
    bad = d2.loc[num.isna() & d2[col].notna(), col].value_counts()
    print(f"\nNon-numeric entries in '{col}': {bad.to_dict()}")