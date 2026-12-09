"""
Employee Engagement, Satisfaction & Burnout Diagnostic Dashboard
Palo Alto Networks - Early-Warning People Analytics

Run:  streamlit run app.py
Data: Palo_Alto_Networks.csv (1,470 rows x 31 columns) in the working directory,
      or upload through the sidebar.
"""

from __future__ import annotations

import io
import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="PANW Engagement & Burnout Diagnostics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CSV = "Palo_Alto_Networks.csv"

ENGAGEMENT_COLS = [
    "JobInvolvement",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
]
STABILITY_COLS = ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction"]
REQUIRED_COLS = [
    "Attrition", "BusinessTravel", "Department", "JobRole", "JobLevel", "OverTime",
    "WorkLifeBalance", "YearsAtCompany", "YearsSinceLastPromotion",
    "YearsInCurrentRole", "YearsWithCurrManager", "DistanceFromHome",
] + ENGAGEMENT_COLS

TRAVEL_MAP = {"Non-Travel": 1, "Travel_Rarely": 2, "Travel_Frequently": 3}
BURNOUT_ORDER = ["Low", "Medium", "High"]
BURNOUT_COLORS = {"Low": "#2E8B57", "Medium": "#F0A202", "High": "#C0392B"}
STATUS_COLORS = {"Stayed": "#1F77B4", "Left": "#D62728"}


# --------------------------------------------------------------------------- #
# Data loading & feature engineering
# --------------------------------------------------------------------------- #
def _normalise_attrition(series: pd.Series) -> pd.Series:
    """Return Attrition as 0/1 integers regardless of Yes/No or 0/1 input."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)
    return series.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})


@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes], path: str) -> pd.DataFrame:
    """Load from uploaded bytes if provided, otherwise from local path."""
    if file_bytes is not None:
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df.copy()
    df["Attrition"] = _normalise_attrition(df["Attrition"])
    if df["Attrition"].isna().any():
        raise ValueError("Attrition column contains values other than Yes/No/1/0.")
    return df


@st.cache_data(show_spinner=False)
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the five required synthetic indices and helper columns."""
    out = df.copy()
    overtime = out["OverTime"].astype(str).str.strip().str.lower().eq("yes")
    low_wlb = out["WorkLifeBalance"] <= 2

    # 1. Engagement Index (1-4): mean of four ordinal dimensions
    out["EngagementIndex"] = out[ENGAGEMENT_COLS].mean(axis=1)

    # 2. Burnout Risk Level and a numeric score (0, 1, 2)
    out["BurnoutLevel"] = np.where(overtime & low_wlb, "High",
                           np.where(overtime | low_wlb, "Medium", "Low"))
    out["BurnoutScore"] = overtime.astype(int) + low_wlb.astype(int)

    # 3. Work-Life Balance Index is the segment mean of WorkLifeBalance
    #    (computed at aggregation time); the raw item is kept as-is.

    # 4. Satisfaction Stability Score: population SD across 3 dimensions.
    #    0 = perfectly consistent; higher = more uneven experience.
    out["SatisfactionStability"] = out[STABILITY_COLS].std(axis=1, ddof=0)

    # 5. Workload Stress Indicator = travel intensity (1-3) x overtime (1-2); range 1-6
    out["TravelIntensity"] = out["BusinessTravel"].map(TRAVEL_MAP)
    out["WorkloadStress"] = out["TravelIntensity"] * np.where(overtime, 2, 1)

    # Helpers
    out["Status"] = np.where(out["Attrition"] == 1, "Left", "Stayed")
    out["OverTimeFlag"] = np.where(overtime, "Yes", "No")
    out["LowWLB"] = low_wlb
    out["TenureBand"] = pd.cut(
        out["YearsAtCompany"], bins=[-1, 1, 3, 5, 10, 100],
        labels=["0-1", "2-3", "4-5", "6-10", "11+"],
    )
    out["StagnationBand"] = pd.cut(
        out["YearsSinceLastPromotion"], bins=[-1, 0, 2, 5, 100],
        labels=["0 yrs", "1-2 yrs", "3-5 yrs", "6+ yrs"],
    )
    return out


def priority_score(df: pd.DataFrame) -> pd.Series:
    """
    Composite 0-100 intervention priority score.
    Weights: engagement deficit 40, burnout 35, workload stress 15, stagnation 10.
    """
    eng_deficit = (4 - df["EngagementIndex"]) / 3.0            # 0..1
    burnout = df["BurnoutScore"] / 2.0                          # 0..1
    stress = (df["WorkloadStress"] - 1) / 5.0                   # 0..1
    stagnation = np.clip(df["YearsSinceLastPromotion"] / 8.0, 0, 1)
    return (40 * eng_deficit + 35 * burnout + 15 * stress + 10 * stagnation).round(1)


def recommend_actions(row: pd.Series) -> str:
    """Rule-based intervention recommendations for a single employee record."""
    actions = []
    if row["OverTime"] == "Yes" and row["WorkLifeBalance"] <= 2:
        actions.append("Workload rebalancing + mandatory time-off")
    elif row["OverTime"] == "Yes":
        actions.append("Workload rebalancing (cap overtime hours)")
    if row["WorkLifeBalance"] <= 2:
        actions.append("Flexible work schedule")
    if row["BusinessTravel"] == "Travel_Frequently":
        actions.append("Travel-load review / rotate assignments")
    if row["EngagementIndex"] < 2.5:
        actions.append("Manager 1:1 check-in within 2 weeks")
    if row["YearsSinceLastPromotion"] >= 4:
        actions.append("Career-path / promotion-readiness discussion")
    if row["JobInvolvement"] <= 2:
        actions.append("Role-fit and project reassignment review")
    if row["YearsAtCompany"] <= 1 and row["EngagementIndex"] < 2.5:
        actions.append("Onboarding buddy / 90-day support")
    return "; ".join(actions) if actions else "Monitor - no immediate action"


# --------------------------------------------------------------------------- #
# Helper analytics
# --------------------------------------------------------------------------- #
def attrition_rate(s: pd.Series) -> float:
    return float(s.mean() * 100) if len(s) else float("nan")


def fmt_pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.1f}%"


def cronbach_alpha(frame: pd.DataFrame) -> float:
    """Cronbach's alpha for internal consistency of the composite."""
    k = frame.shape[1]
    item_var = frame.var(axis=0, ddof=1).sum()
    total_var = frame.sum(axis=1).var(ddof=1)
    if total_var == 0 or k < 2:
        return float("nan")
    return float(k / (k - 1) * (1 - item_var / total_var))


@st.cache_data(show_spinner=False)
def fit_attrition_model(df: pd.DataFrame) -> dict:
    """Standardised logistic regression on the diagnostic indices (for context)."""
    feats = ["EngagementIndex", "BurnoutScore", "WorkloadStress",
             "SatisfactionStability", "WorkLifeBalance", "YearsSinceLastPromotion"]
    X, y = df[feats], df["Attrition"]
    if y.nunique() < 2 or y.value_counts().min() < 5:
        return {"auc": float("nan"), "coefs": pd.DataFrame()}
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    folds = int(min(5, y.value_counts().min()))
    auc = cross_val_score(pipe, X, y, cv=max(folds, 2), scoring="roc_auc").mean()
    pipe.fit(X, y)
    coefs = pd.DataFrame({
        "Feature": feats,
        "Odds ratio per 1 SD": np.exp(pipe[-1].coef_[0]).round(3),
    }).sort_values("Odds ratio per 1 SD", ascending=False)
    return {"auc": float(auc), "coefs": coefs}


def kpi_row(items: list[tuple[str, str, Optional[str]]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help=help_text)


def empty_guard(df: pd.DataFrame) -> bool:
    if df.empty:
        st.warning("No employees match the current filters. Relax the sidebar filters.")
        return True
    return False


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar_controls(df_all: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    depts = sorted(df_all["Department"].unique())
    sel_depts = st.sidebar.multiselect("Department", depts, default=depts)

    roles_avail = sorted(df_all.loc[df_all["Department"].isin(sel_depts), "JobRole"].unique())
    sel_roles = st.sidebar.multiselect("Job Role", roles_avail, default=roles_avail)

    ot_choice = st.sidebar.radio(
        "Overtime", ["All employees", "Overtime only", "No overtime only"], index=0
    )

    thr = st.sidebar.slider(
        "Engagement threshold (flag employees below)", 1.0, 4.0, 2.5, 0.25,
        help="Employees with Engagement Index below this value are treated as low-engagement.",
    )

    t_min, t_max = int(df_all["YearsAtCompany"].min()), int(df_all["YearsAtCompany"].max())
    tenure = st.sidebar.slider("Tenure range (years at company)", t_min, t_max, (t_min, t_max))

    st.session_state["threshold"] = thr

    mask = (
        df_all["Department"].isin(sel_depts)
        & df_all["JobRole"].isin(sel_roles)
        & df_all["YearsAtCompany"].between(tenure[0], tenure[1])
    )
    if ot_choice == "Overtime only":
        mask &= df_all["OverTimeFlag"] == "Yes"
    elif ot_choice == "No overtime only":
        mask &= df_all["OverTimeFlag"] == "No"

    filtered = df_all[mask].copy()
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**{len(filtered):,}** of {len(df_all):,} employees in view")
    return filtered


# --------------------------------------------------------------------------- #
# Tab 1: Engagement Health Overview
# --------------------------------------------------------------------------- #
def tab_engagement(df: pd.DataFrame, thr: float) -> None:
    if empty_guard(df):
        return
    st.subheader("Engagement Health Overview")

    low_share = (df["EngagementIndex"] < thr).mean() * 100
    kpi_row([
        ("Engagement Index (1-4)", f"{df['EngagementIndex'].mean():.2f}", "Mean of four ordinal dimensions"),
        ("Below threshold", fmt_pct(low_share), f"Share with Engagement Index < {thr:.2f}"),
        ("Work-Life Balance Index", f"{df['WorkLifeBalance'].mean():.2f}", "Mean WorkLifeBalance (1-4)"),
        ("Satisfaction Stability (SD)", f"{df['SatisfactionStability'].mean():.2f}",
         "Mean SD across Job, Environment, Relationship satisfaction. Lower = more consistent."),
        ("Attrition rate", fmt_pct(attrition_rate(df["Attrition"])), "Share of employees who left"),
    ])

    c1, c2 = st.columns(2)
    with c1:
        long = df.melt(value_vars=ENGAGEMENT_COLS + ["WorkLifeBalance"],
                       var_name="Dimension", value_name="Rating")
        dist = long.groupby(["Dimension", "Rating"]).size().reset_index(name="Count")
        dist["Share"] = dist["Count"] / dist.groupby("Dimension")["Count"].transform("sum") * 100
        fig = px.bar(dist, x="Dimension", y="Share", color=dist["Rating"].astype(str),
                     category_orders={"color": ["1", "2", "3", "4"]},
                     color_discrete_sequence=["#C0392B", "#F0A202", "#6FA8DC", "#2E8B57"],
                     labels={"Share": "% of employees", "color": "Rating (1=low, 4=high)"},
                     title="Rating distribution by dimension")
        fig.update_layout(barmode="stack", xaxis_title=None, legend_title_text="Rating")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(df, x="EngagementIndex", color="Status", nbins=24, barmode="overlay",
                           opacity=0.65, color_discrete_map=STATUS_COLORS, histnorm="percent",
                           title="Engagement Index distribution: Stayed vs. Left")
        fig.add_vline(x=thr, line_dash="dash", line_color="black",
                      annotation_text=f"Threshold {thr:.2f}")
        fig.update_layout(yaxis_title="% within group")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        comp = (df.groupby("Status")[ENGAGEMENT_COLS + ["WorkLifeBalance"]].mean()
                  .reset_index().melt(id_vars="Status", var_name="Dimension", value_name="Mean"))
        fig = px.bar(comp, x="Dimension", y="Mean", color="Status", barmode="group",
                     color_discrete_map=STATUS_COLORS, range_y=[1, 4],
                     title="Mean rating by dimension: Stayed vs. Left")
        fig.update_layout(xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        bins = pd.cut(df["EngagementIndex"], [0, 2.0, 2.5, 3.0, 3.5, 4.01], right=False,
                      labels=["<2.0", "2.0-2.49", "2.5-2.99", "3.0-3.49", "3.5-4.0"])
        att = df.groupby(bins, observed=True)["Attrition"].agg(["mean", "size"]).reset_index()
        att["mean"] *= 100
        fig = px.bar(att, x="EngagementIndex", y="mean", text=att["mean"].round(1).astype(str) + "%",
                     hover_data={"size": True}, color_discrete_sequence=["#8E44AD"],
                     labels={"mean": "Attrition rate (%)", "EngagementIndex": "Engagement Index band", "size": "n"},
                     title="Attrition rate by Engagement Index band")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Index quality check (ordinal scale validation)", expanded=False):
        alpha = cronbach_alpha(df[ENGAGEMENT_COLS])
        corr = df[ENGAGEMENT_COLS].corr(method="spearman")
        st.markdown(
            f"**Cronbach's alpha of the 4-item Engagement Index: {alpha:.2f}.** "
            "Values near zero mean the four dimensions move independently, so the composite "
            "is best read as a *summary of four separate signals* rather than a single latent trait. "
            "Inspect individual dimensions before acting on a composite score."
        )
        fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Spearman correlation between dimensions")
        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab 2: Burnout Risk Dashboard
# --------------------------------------------------------------------------- #
def tab_burnout(df: pd.DataFrame) -> None:
    if empty_guard(df):
        return
    st.subheader("Burnout Risk Dashboard")

    lvl = df["BurnoutLevel"].value_counts().reindex(BURNOUT_ORDER).fillna(0).astype(int)
    kpi_row([
        ("High burnout risk", f"{lvl['High']:,}", "Overtime = Yes AND WorkLifeBalance <= 2"),
        ("Medium burnout risk", f"{lvl['Medium']:,}", "Overtime = Yes OR WorkLifeBalance <= 2"),
        ("Low burnout risk", f"{lvl['Low']:,}", "Neither condition"),
        ("Avg Workload Stress (1-6)", f"{df['WorkloadStress'].mean():.2f}", "Travel intensity x overtime"),
        ("Overtime rate", fmt_pct((df['OverTimeFlag'] == 'Yes').mean() * 100), None),
    ])

    c1, c2 = st.columns(2)
    with c1:
        by_lvl = (df.groupby("BurnoutLevel")["Attrition"].agg(["mean", "size"])
                    .reindex(BURNOUT_ORDER).reset_index())
        by_lvl["mean"] *= 100
        fig = px.bar(by_lvl, x="BurnoutLevel", y="mean", color="BurnoutLevel",
                     color_discrete_map=BURNOUT_COLORS, hover_data={"size": True},
                     text=by_lvl["mean"].round(1).astype(str) + "%",
                     labels={"mean": "Attrition rate (%)", "size": "n", "BurnoutLevel": "Burnout level"},
                     title="Attrition rate by burnout level")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        seg = (df.groupby(["OverTimeFlag", "WorkLifeBalance"])
                 .agg(Attrition=("Attrition", "mean"), n=("Attrition", "size")).reset_index())
        seg["Attrition"] *= 100
        fig = px.density_heatmap(seg, x="WorkLifeBalance", y="OverTimeFlag", z="Attrition",
                                 histfunc="avg", color_continuous_scale="Reds", text_auto=".1f",
                                 title="Attrition % by Overtime x Work-Life Balance")
        fig.update_xaxes(type="category", categoryorder="category ascending")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Overtime & work-life imbalance")
    rng = np.random.default_rng(42)
    jit = df.assign(
        WLB_j=df["WorkLifeBalance"] + rng.uniform(-0.22, 0.22, len(df)),
        OT_j=(df["OverTimeFlag"] == "Yes").astype(int) + rng.uniform(-0.22, 0.22, len(df)),
    )
    fig = px.scatter(
        jit, x="WLB_j", y="OT_j", color="BurnoutLevel", symbol="Status",
        color_discrete_map=BURNOUT_COLORS, opacity=0.6,
        hover_data=["JobRole", "EngagementIndex", "WorkloadStress", "YearsAtCompany"],
        labels={"WLB_j": "Work-Life Balance (1=poor, 4=excellent)", "OT_j": "Overtime (0=No, 1=Yes)"},
        title="Overtime vs. Work-Life Balance (jittered for visibility)",
    )
    fig.update_yaxes(tickvals=[0, 1], ticktext=["No", "Yes"])
    fig.update_xaxes(tickvals=[1, 2, 3, 4])
    fig.add_shape(type="rect", x0=0.5, x1=2.5, y0=0.5, y1=1.5, line=dict(color="#C0392B", dash="dash"))
    fig.add_annotation(x=1.5, y=1.55, text="High-risk zone", showarrow=False, font=dict(color="#C0392B"))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Travel & commute workload stress")
    c3, c4 = st.columns(2)
    with c3:
        ws = (df.groupby(["BusinessTravel", "OverTimeFlag"])["Attrition"]
                .agg(["mean", "size"]).reset_index())
        ws["mean"] *= 100
        fig = px.bar(ws, x="BusinessTravel", y="mean", color="OverTimeFlag", barmode="group",
                     category_orders={"BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]},
                     color_discrete_map={"Yes": "#C0392B", "No": "#1F77B4"},
                     hover_data={"size": True},
                     labels={"mean": "Attrition rate (%)", "OverTimeFlag": "Overtime", "size": "n"},
                     title="Attrition by travel frequency and overtime")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        wsi = (df.groupby("WorkloadStress")["Attrition"].agg(["mean", "size"]).reset_index())
        wsi["mean"] *= 100
        fig = px.line(wsi, x="WorkloadStress", y="mean", markers=True, hover_data={"size": True},
                      labels={"mean": "Attrition rate (%)", "WorkloadStress": "Workload Stress Indicator"},
                      title="Attrition rises with Workload Stress Indicator")
        fig.update_xaxes(tickvals=[1, 2, 3, 4, 6])
        st.plotly_chart(fig, use_container_width=True)

    dist_bins = pd.cut(df["DistanceFromHome"], [0, 5, 10, 20, 100],
                       labels=["1-5 km/mi", "6-10", "11-20", "21+"])
    commute = df.groupby(dist_bins, observed=True).agg(
        Attrition=("Attrition", "mean"), Stress=("WorkloadStress", "mean"), n=("Attrition", "size")
    ).reset_index()
    commute["Attrition"] *= 100
    fig = px.bar(commute, x="DistanceFromHome", y="Attrition", hover_data=["Stress", "n"],
                 text=commute["Attrition"].round(1).astype(str) + "%",
                 color_discrete_sequence=["#5D6D7E"],
                 labels={"Attrition": "Attrition rate (%)", "DistanceFromHome": "Distance from home"},
                 title="Commute distance and attrition")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### High-risk segments (Role x Department)")
    seg_tbl = (df.groupby(["Department", "JobRole"])
                 .agg(Headcount=("Attrition", "size"),
                      HighBurnout=("BurnoutLevel", lambda s: (s == "High").sum()),
                      OvertimePct=("OverTimeFlag", lambda s: (s == "Yes").mean() * 100),
                      LowWLBPct=("LowWLB", lambda s: s.mean() * 100),
                      AvgStress=("WorkloadStress", "mean"),
                      AttritionPct=("Attrition", lambda s: s.mean() * 100))
                 .reset_index())
    seg_tbl["HighBurnoutPct"] = seg_tbl["HighBurnout"] / seg_tbl["Headcount"] * 100
    seg_tbl = seg_tbl.sort_values(["HighBurnoutPct", "AttritionPct"], ascending=False).round(1)
    st.dataframe(seg_tbl, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 3: Role & Career Stage Analysis
# --------------------------------------------------------------------------- #
def tab_career(df: pd.DataFrame) -> None:
    if empty_guard(df):
        return
    st.subheader("Role & Career Stage Analysis")

    c1, c2 = st.columns(2)
    with c1:
        piv = df.pivot_table(index="JobRole", columns="JobLevel", values="EngagementIndex", aggfunc="mean")
        fig = px.imshow(piv.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn",
                        zmin=2.0, zmax=3.5, labels=dict(color="Engagement"),
                        title="Mean Engagement Index: Job Role x Job Level")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Blank cells mean no employees in that role-level combination.")
    with c2:
        cnt = df.pivot_table(index="JobRole", columns="JobLevel", values="Attrition", aggfunc="size")
        att = df.pivot_table(index="JobRole", columns="JobLevel", values="Attrition", aggfunc="mean") * 100
        att = att.where(cnt >= 10)  # suppress unstable small cells
        fig = px.imshow(att.round(1), text_auto=True, aspect="auto", color_continuous_scale="Reds",
                        labels=dict(color="Attrition %"),
                        title="Attrition %: Job Role x Job Level (cells with n >= 10)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Tenure vs. engagement")
    ten = (df.groupby("YearsAtCompany")
             .agg(Engagement=("EngagementIndex", "mean"), n=("EngagementIndex", "size"),
                  Attrition=("Attrition", "mean")).reset_index())
    ten = ten[ten["n"] >= 8]
    ten["Attrition"] *= 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ten["YearsAtCompany"], y=ten["Engagement"], mode="markers+lines",
                             name="Mean Engagement", line=dict(color="#1F77B4", width=1),
                             marker=dict(size=np.clip(ten["n"] / 3, 6, 22))))
    if len(ten) >= 4:
        deg = 2 if len(ten) >= 6 else 1
        coef = np.polyfit(ten["YearsAtCompany"], ten["Engagement"], deg, w=np.sqrt(ten["n"]))
        xs = np.linspace(ten["YearsAtCompany"].min(), ten["YearsAtCompany"].max(), 100)
        fig.add_trace(go.Scatter(x=xs, y=np.polyval(coef, xs), mode="lines", name="Trend (weighted fit)",
                                 line=dict(color="#C0392B", dash="dash", width=3)))
    fig.add_trace(go.Bar(x=ten["YearsAtCompany"], y=ten["Attrition"], name="Attrition %",
                         yaxis="y2", opacity=0.25, marker_color="#8E44AD"))
    fig.update_layout(
        title="Tenure vs. Engagement (marker size = headcount; years with n >= 8)",
        xaxis_title="Years at company",
        yaxis=dict(title="Mean Engagement Index", range=[2.0, 3.6]),
        yaxis2=dict(title="Attrition %", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        tb = (df.groupby("TenureBand", observed=True)
                .agg(Engagement=("EngagementIndex", "mean"), Attrition=("Attrition", "mean"),
                     n=("Attrition", "size")).reset_index())
        tb["Attrition"] *= 100
        fig = px.bar(tb, x="TenureBand", y="Attrition", hover_data=["Engagement", "n"],
                     text=tb["Attrition"].round(1).astype(str) + "%",
                     color_discrete_sequence=["#8E44AD"],
                     labels={"TenureBand": "Tenure band (years)", "Attrition": "Attrition rate (%)"},
                     title="Early-tenure attrition curve")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        sg = (df.groupby("StagnationBand", observed=True)
                .agg(Engagement=("EngagementIndex", "mean"),
                     LowJobSat=("JobSatisfaction", lambda s: (s <= 2).mean() * 100),
                     LowEngagement=("EngagementIndex", lambda s: (s < st.session_state.get("threshold", 2.5)).mean() * 100),
                     Attrition=("Attrition", "mean"), n=("Attrition", "size")).reset_index())
        sg["Attrition"] *= 100
        melt = sg.melt(id_vars=["StagnationBand", "n"],
                       value_vars=["LowJobSat", "LowEngagement", "Attrition"],
                       var_name="Metric", value_name="Percent")
        fig = px.bar(melt, x="StagnationBand", y="Percent", color="Metric", barmode="group",
                     hover_data=["n"],
                     labels={"StagnationBand": "Time since last promotion", "Percent": "% of employees"},
                     title="Promotion stagnation: dissatisfaction and attrition")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Stagnation-linked disengagement")
    d = df[["YearsSinceLastPromotion", "YearsInCurrentRole", "YearsWithCurrManager",
            "EngagementIndex", "JobSatisfaction", "Attrition"]].corr(method="spearman").round(2)
    fig = px.imshow(d, text_auto=True, color_continuous_scale="RdBu_r", zmin=-0.5, zmax=0.5,
                    title="Spearman correlations: career-stage variables vs. engagement & attrition")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Correlations near zero indicate that, in this dataset, time-based career variables "
               "do not linearly predict engagement; segment-level patterns above should guide action.")


# --------------------------------------------------------------------------- #
# Tab 4: Manager Action Panel & Priority Alerts
# --------------------------------------------------------------------------- #
def tab_actions(df: pd.DataFrame, thr: float) -> None:
    if empty_guard(df):
        return
    st.subheader("Manager Action Panel & Priority Alerts")

    work = df.copy()
    work["PriorityScore"] = priority_score(work)
    work["Recommendations"] = work.apply(recommend_actions, axis=1)

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        rule = st.selectbox("Alert rule", [
            "Low engagement AND medium/high burnout",
            "Low engagement OR high burnout",
            "High burnout only",
            "Low engagement only",
        ])
    with c2:
        only_active = st.checkbox("Current employees only (exclude those who left)", value=True)
    with c3:
        top_n = st.slider("Max rows to show", 10, 500, 100, 10)

    low_eng = work["EngagementIndex"] < thr
    med_hi = work["BurnoutLevel"].isin(["Medium", "High"])
    high = work["BurnoutLevel"] == "High"
    mask = {
        "Low engagement AND medium/high burnout": low_eng & med_hi,
        "Low engagement OR high burnout": low_eng | high,
        "High burnout only": high,
        "Low engagement only": low_eng,
    }[rule]
    if only_active:
        mask &= work["Attrition"] == 0
    alerts = work[mask].sort_values("PriorityScore", ascending=False)

    kpi_row([
        ("Employees flagged", f"{len(alerts):,}", None),
        ("Critical (priority >= 60)", f"{(alerts['PriorityScore'] >= 60).sum():,}", None),
        ("Avg priority score", f"{alerts['PriorityScore'].mean():.1f}" if len(alerts) else "n/a", None),
        ("Flagged on overtime", f"{(alerts['OverTimeFlag'] == 'Yes').sum():,}", None),
    ])

    if alerts.empty:
        st.info("No employees match this alert rule with the current filters.")
    else:
        show_cols = ["PriorityScore", "Department", "JobRole", "JobLevel", "YearsAtCompany",
                     "YearsSinceLastPromotion", "EngagementIndex", "BurnoutLevel", "WorkLifeBalance",
                     "OverTime", "BusinessTravel", "WorkloadStress", "Recommendations"]
        table = alerts[show_cols].head(top_n).copy()
        table["EngagementIndex"] = table["EngagementIndex"].round(2)
        st.dataframe(
            table, use_container_width=True,
            column_config={
                "PriorityScore": st.column_config.ProgressColumn(
                    "Priority", min_value=0, max_value=100, format="%.1f"),
                "Recommendations": st.column_config.TextColumn("Recommended actions", width="large"),
            },
        )
        st.download_button(
            "Download full alert list (CSV)",
            data=alerts[show_cols].to_csv(index=False).encode("utf-8"),
            file_name="priority_alerts.csv", mime="text/csv",
        )
        st.caption("Row-level data is pseudonymous in this dataset (no names or IDs). In production, "
                   "restrict this view to authorised HR business partners and managers with a need to know.")

    st.markdown("##### Intervention playbook")
    playbook = pd.DataFrame([
        ("Workload rebalancing", "Overtime = Yes", "Cap overtime, redistribute tickets/projects, review staffing",
         int(((work["OverTimeFlag"] == "Yes") & mask).sum())),
        ("Mandatory time-off", "Overtime = Yes AND WLB <= 2", "Schedule protected leave within 30 days",
         int((high & mask).sum())),
        ("Flexible work schedule", "WorkLifeBalance <= 2", "Offer flexible hours / hybrid arrangements",
         int((work["LowWLB"] & mask).sum())),
        ("Manager check-in", f"Engagement < {thr:.2f}", "Structured 1:1 within two weeks; document actions",
         int((low_eng & mask).sum())),
        ("Travel-load review", "Travel_Frequently", "Rotate travel, add recovery days",
         int(((work["BusinessTravel"] == "Travel_Frequently") & mask).sum())),
        ("Career conversation", "No promotion for 4+ years", "Promotion-readiness and development plan",
         int(((work["YearsSinceLastPromotion"] >= 4) & mask).sum())),
    ], columns=["Intervention", "Trigger", "Action", "Employees in current alert list"])
    st.dataframe(playbook, use_container_width=True, hide_index=True)

    st.markdown("##### Context: how well do the indices relate to attrition?")
    model = fit_attrition_model(df)
    if np.isnan(model["auc"]):
        st.info("Not enough attrition cases in the current filter to fit a reference model.")
    else:
        m1, m2 = st.columns([1, 2])
        m1.metric("Cross-validated AUC", f"{model['auc']:.2f}",
                  help="Descriptive reference only. Not a decision model. Do not use for individual employment decisions.")
        m2.dataframe(model["coefs"], use_container_width=True, hide_index=True)
    st.caption("This panel supports supportive interventions (workload, time-off, flexibility, check-ins). "
               "It must not be used for disciplinary, compensation or termination decisions.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("🛡️ Palo Alto Networks: Engagement, Satisfaction & Burnout Diagnostics")
    st.caption("Early-warning people analytics: detect declining engagement and burnout risk "
               "before employees reach resignation decisions.")

    st.sidebar.header("Data")
    uploaded = st.sidebar.file_uploader("Upload CSV (fallback)", type=["csv"],
                                        help="If omitted, the app reads Palo_Alto_Networks.csv from the working directory.")
    try:
        if uploaded is not None:
            raw = load_data(uploaded.getvalue(), DEFAULT_CSV)
        elif os.path.exists(DEFAULT_CSV):
            raw = load_data(None, DEFAULT_CSV)
        else:
            st.info(f"Place `{DEFAULT_CSV}` next to app.py or upload a CSV in the sidebar.")
            st.stop()
    except Exception as exc:  # surface any parsing / schema problem to the user
        st.error(f"Could not load data: {exc}")
        st.stop()

    df_all = engineer_features(raw)
    filtered = sidebar_controls(df_all)
    thr = st.session_state.get("threshold", 2.5)

    t1, t2, t3, t4 = st.tabs([
        "📊 Engagement Health",
        "🔥 Burnout Risk",
        "🧭 Role & Career Stage",
        "🚨 Manager Action Panel",
    ])
    with t1:
        tab_engagement(filtered, thr)
    with t2:
        tab_burnout(filtered)
    with t3:
        tab_career(filtered)
    with t4:
        tab_actions(filtered, thr)

    st.markdown("---")
    st.caption("Indices: Engagement = mean(JobInvolvement, JobSatisfaction, EnvironmentSatisfaction, "
               "RelationshipSatisfaction). Burnout: High = OverTime & WLB<=2; Medium = either; Low = neither. "
               "Stability = SD of Job/Environment/Relationship satisfaction. "
               "Workload Stress = travel (1-3) x overtime (1-2).")


if __name__ == "__main__":
    main()
