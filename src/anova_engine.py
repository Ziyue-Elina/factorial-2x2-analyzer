from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tiktok_2x2_data.csv"


def load_2x2_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load real TikTok data and prepare 2x2 factorial groups."""
    df = pd.read_csv(csv_path)
    for col in ["plays", "likes", "comments", "shares", "saves", "duration_sec", "fans"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["engagement_rate"] = (
        (df["likes"] + df["comments"] + df["shares"] + df["saves"])
        / df["plays"].clip(lower=1)
    ) * 100.0
    df["video_length"] = np.where(df["duration_sec"] < 30, "Short (<30s)", "Long (>=30s)")
    df["creator_type"] = np.where(df["verified"] == True, "Verified", "Non-Verified")
    return df


def run_two_way_anova(
    df: pd.DataFrame, factor_a: str, factor_b: str, metric: str
) -> pd.DataFrame:
    """Compute Type-I/II-style Two-Way ANOVA for a 2x2 design in pure Python."""
    sub = df[[factor_a, factor_b, metric]].dropna().copy()
    grand_mean = sub[metric].mean()
    n_total = len(sub)

    # Cell means and counts
    cell_stats = sub.groupby([factor_a, factor_b])[metric].agg(["count", "mean"]).reset_index()

    # Sum of Squares Total (SST) and Within-Cell Error (SSE)
    sst = float(((sub[metric] - grand_mean) ** 2).sum())
    merged = sub.merge(cell_stats, on=[factor_a, factor_b], suffixes=("", "_cell"))
    sse = float(((merged[metric] - merged["mean"]) ** 2).sum())

    # Marginal means for Factor A and Factor B
    a_means = sub.groupby(factor_a)[metric].agg(["count", "mean"])
    b_means = sub.groupby(factor_b)[metric].agg(["count", "mean"])

    ssa = float((a_means["count"] * (a_means["mean"] - grand_mean) ** 2).sum())
    ssb = float((b_means["count"] * (b_means["mean"] - grand_mean) ** 2).sum())
    ss_cells = sst - sse
    ss_ab = max(ss_cells - ssa - ssb, 0.0)

    df_a = max(len(a_means) - 1, 1)
    df_b = max(len(b_means) - 1, 1)
    df_ab = df_a * df_b
    df_err = max(n_total - len(cell_stats), 1)

    ms_a = ssa / df_a
    ms_b = ssb / df_b
    ms_ab = ss_ab / df_ab
    ms_err = sse / df_err if sse > 0 else 1e-9

    f_a, f_b, f_ab = ms_a / ms_err, ms_b / ms_err, ms_ab / ms_err
    p_a = float(stats.f.sf(f_a, df_a, df_err))
    p_b = float(stats.f.sf(f_b, df_b, df_err))
    p_ab = float(stats.f.sf(f_ab, df_ab, df_err))

    return pd.DataFrame(
        [
            {"Effect": f"Main Effect: {factor_a}", "df": df_a, "SS": round(ssa, 2), "F": round(f_a, 3), "p_value": round(p_a, 4)},
            {"Effect": f"Main Effect: {factor_b}", "df": df_b, "SS": round(ssb, 2), "F": round(f_b, 3), "p_value": round(p_b, 4)},
            {"Effect": f"Interaction: {factor_a} × {factor_b}", "df": df_ab, "SS": round(ss_ab, 2), "F": round(f_ab, 3), "p_value": round(p_ab, 4)},
            {"Effect": "Residual (Error)", "df": df_err, "SS": round(sse, 2), "F": np.nan, "p_value": np.nan},
        ]
    )
