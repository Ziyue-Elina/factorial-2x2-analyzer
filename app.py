import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.anova_engine import load_2x2_data, run_two_way_anova

st.set_page_config(
    page_title="Ziyue | 2×2 Experiment Studio",
    page_icon="🔬",
    layout="wide",
)

# --- Custom CSS for Portfolio Polish ---
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.18);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.92;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 0.9rem 1rem;
        border-radius: 12px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .footer-note {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🔬 2×2 Factorial Experiment Studio</h1>
        <p>Built by <b>Ziyue</b> · Based on Python (Two-Way ANOVA, Interaction Plots & What-If Simulator)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Personal Card + Data Source ---
st.sidebar.markdown("### 👋 Ziyue")
st.sidebar.caption("Marketing Analytics & Experimentation Portfolio")
st.sidebar.markdown("[GitHub Profile](https://github.com/ziyuezou)")
st.sidebar.divider()

st.sidebar.header("📂 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your own CSV (optional)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Loaded custom CSV ({len(df)} rows)")
else:
    df = load_2x2_data()
    st.sidebar.info(f"Using real TikTok dataset ({len(df)} videos)")

# --- 2x2 Factor Controls ---
st.sidebar.header("🎛️ 2×2 Design Controls")
binary_cols = [c for c in df.columns if df[c].nunique() == 2]
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ["fans"]]

if len(binary_cols) < 2 or not numeric_cols:
    st.error("Dataset needs at least two 2-level factor columns and one numeric metric column.")
    st.stop()

idx_a = binary_cols.index("video_length") if "video_length" in binary_cols else 0
factor_a = st.sidebar.selectbox("Factor A (2 levels)", options=binary_cols, index=idx_a)

remaining_b = [c for c in binary_cols if c != factor_a]
idx_b = remaining_b.index("creator_type") if "creator_type" in remaining_b else 0
factor_b = st.sidebar.selectbox("Factor B (2 levels)", options=remaining_b, index=idx_b)

idx_m = numeric_cols.index("engagement_rate") if "engagement_rate" in numeric_cols else 0
metric = st.sidebar.selectbox("Outcome Metric", options=numeric_cols, index=idx_m)

alpha = st.sidebar.slider("Significance Level (α)", min_value=0.01, max_value=0.10, value=0.05, step=0.01)

# --- Run Two-Way ANOVA ---
anova_df = run_two_way_anova(df, factor_a, factor_b, metric)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Observations", f"{len(df):,}")
for col, row_idx, label in [
    (c2, 0, f"Main Effect: {factor_a}"),
    (c3, 1, f"Main Effect: {factor_b}"),
    (c4, 2, "Interaction (A × B)"),
]:
    p_val = anova_df.loc[row_idx, "p_value"]
    sig = "Significant ✅" if p_val < alpha else "Not Significant ❌"
    col.metric(label, f"p = {p_val:.4f}", sig)

st.write("")

PALETTE = ["#2563eb", "#f97316"]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Interaction & Cell Means",
        "📦 Distributions",
        "📋 ANOVA Table & Takeaways",
        "🎛️ What-If Interaction Simulator",
    ]
)

with tab1:
    cell_stats = (
        df.groupby([factor_a, factor_b], as_index=False)[metric]
        .agg(Count="count", Mean="mean", Std="std")
    )
    cell_stats["SE"] = cell_stats["Std"] / np.sqrt(cell_stats["Count"])

    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.subheader("Interaction Plot (with Standard Error Bars)")
        fig_inter = px.line(
            cell_stats,
            x=factor_a,
            y="Mean",
            color=factor_b,
            error_y="SE",
            markers=True,
            color_discrete_sequence=PALETTE,
            template="plotly_white",
            title=f"{factor_a} × {factor_b} on {metric}",
        )
        fig_inter.update_traces(line=dict(width=3.5), marker=dict(size=10))
        st.plotly_chart(fig_inter, use_container_width=True)

    with col_r:
        st.subheader("2×2 Cell Means Heatmap")
        pivot_df = cell_stats.pivot(index=factor_b, columns=factor_a, values="Mean")
        fig_heat = px.imshow(
            pivot_df,
            text_auto=".2f",
            color_continuous_scale="Blues",
            template="plotly_white",
            title=f"Mean {metric} by Cell",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    st.subheader("4-Cell Summary")
    st.dataframe(
        cell_stats.style.format({"Mean": "{:.2f}", "Std": "{:.2f}", "SE": "{:.2f}"}),
        use_container_width=True,
    )

with tab2:
    col_v, col_h = st.columns(2)
    with col_v:
        st.subheader("Violin & Box Distribution")
        fig_violin = px.violin(
            df,
            x=factor_a,
            y=metric,
            color=factor_b,
            box=True,
            points="outliers",
            color_discrete_sequence=PALETTE,
            template="plotly_white",
            title=f"Distribution of {metric} Across 4 Cells",
        )
        st.plotly_chart(fig_violin, use_container_width=True)

    with col_h:
        st.subheader("Histogram by Factor A")
        fig_hist = px.histogram(
            df,
            x=metric,
            color=factor_a,
            barmode="overlay",
            opacity=0.65,
            nbins=30,
            color_discrete_sequence=PALETTE,
            template="plotly_white",
            title=f"{metric} Histogram",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

with tab3:
    st.subheader("Two-Way ANOVA Results")
    st.dataframe(anova_df, use_container_width=True)
    st.download_button(
        label="⬇️ Download ANOVA Results (CSV)",
        data=anova_df.to_csv(index=False).encode("utf-8"),
        file_name="two_way_anova_results.csv",
        mime="text/csv",
    )

    st.subheader("Plain-English Takeaways")
    p_a, p_b, p_ab = anova_df.loc[0, "p_value"], anova_df.loc[1, "p_value"], anova_df.loc[2, "p_value"]
    if p_ab < alpha:
        st.success(
            f"**Significant Interaction (p = {p_ab:.4f} < {alpha}):** The effect of **{factor_a}** "
            f"depends on **{factor_b}**. Look at the non-parallel lines in Tab 1!"
        )
    else:
        st.info(
            f"**No Significant Interaction (p = {p_ab:.4f} ≥ {alpha}):** The effect of **{factor_a}** "
            f"is fairly consistent across levels of **{factor_b}**."
        )

    if p_a < alpha:
        st.write(f"- **{factor_a}** has a statistically significant main effect (`p = {p_a:.4f}`).")
    if p_b < alpha:
        st.write(f"- **{factor_b}** has a statistically significant main effect (`p = {p_b:.4f}`).")

with tab4:
    st.subheader("🎛️ Interactive What-If 2×2 Simulator")
    st.write("Drag the 4 cell sliders below to see how changing group means creates or removes an interaction effect.")
    s1, s2, s3, s4 = st.columns(4)
    a1_b1 = s1.slider("A1 × B1 Mean", 0.0, 20.0, 8.0, 0.5)
    a1_b2 = s2.slider("A1 × B2 Mean", 0.0, 20.0, 9.0, 0.5)
    a2_b1 = s3.slider("A2 × B1 Mean", 0.0, 20.0, 5.0, 0.5)
    a2_b2 = s4.slider("A2 × B2 Mean", 0.0, 20.0, 12.0, 0.5)

    sim_df = pd.DataFrame(
        {
            "Factor A": ["Level A1", "Level A1", "Level A2", "Level A2"],
            "Factor B": ["Level B1", "Level B2", "Level B1", "Level B2"],
            "Simulated Mean": [a1_b1, a1_b2, a2_b1, a2_b2],
        }
    )
    fig_sim = px.line(
        sim_df,
        x="Factor A",
        y="Simulated Mean",
        color="Factor B",
        markers=True,
        range_y=[0, 22],
        color_discrete_sequence=PALETTE,
        template="plotly_white",
        title="Simulated 2×2 Interaction Plot",
    )
    fig_sim.update_traces(line=dict(width=4), marker=dict(size=12))
    st.plotly_chart(fig_sim, use_container_width=True)

st.markdown(
    '<div class="footer-note">Designed & Built by <b>Ziyue</b> · '
    '<a href="https://github.com/ziyuezou" target="_blank">GitHub</a></div>',
    unsafe_allow_html=True,
)
