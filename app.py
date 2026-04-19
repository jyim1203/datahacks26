import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Ocean Habitable Zone Explorer", layout="wide")
st.title("Ocean Habitable Zone Explorer")
st.caption("Predicting changes in ocean habitable thickness using Argo float data (2010–2024)")

@st.cache_data
def load_data():
    trend   = pd.read_csv("trend_map_2010_2024.csv")
    basin   = pd.read_csv("basin_summary.csv")
    fi      = pd.read_csv("feature_importance.csv")
    metrics = json.load(open("model_metrics.json"))
    return trend, basin, fi, metrics

trend, basin, fi, metrics = load_data()

tab1, tab2, tab3 = st.tabs(["🌍 Trend Map", "📊 Basin Summary", "🤖 Model"])

# ── Tab 1: Trend Map ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("Predicted Change in Ocean Habitable Thickness (2010 → 2024)")
    st.caption("Green = growing / stable   |   Red = shrinking   |   Grey = no Argo coverage")

    pivot = trend.pivot(index="lat", columns="lon", values="delta")
    lats  = pivot.index.values
    lons  = pivot.columns.values
    Z     = pivot.values

    valid = Z[~np.isnan(Z)]
    vmax  = float(np.percentile(np.abs(valid), 97)) if len(valid) else 100.0

    fig = go.Figure(go.Heatmap(
        x=lons, y=lats, z=Z,
        colorscale="RdYlGn",
        zmid=0, zmin=-vmax, zmax=vmax,
        colorbar=dict(title="Δ Habitable<br>Thickness (dbar)"),
        hovertemplate="Lat: %{y:.1f}°<br>Lon: %{x:.1f}°<br>Δ: %{z:.1f} dbar<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(title="Longitude", range=[-180, 180]),
        yaxis=dict(title="Latitude",  range=[-90,   90], scaleanchor="x", scaleratio=0.5),
        height=500,
        margin=dict(l=40, r=40, t=20, b=40),
    )
    fig.add_hline(y=0,     line=dict(color="white", width=0.8, dash="dot"))
    fig.add_hline(y=23.5,  line=dict(color="white", width=0.5, dash="dot"))
    fig.add_hline(y=-23.5, line=dict(color="white", width=0.5, dash="dot"))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    shrinking = int((trend["delta"] < -10).sum())
    growing   = int((trend["delta"] >  10).sum())
    total     = int(trend["delta"].notna().sum())
    col1.metric("Grid cells shrinking >10 dbar", shrinking)
    col2.metric("Grid cells growing >10 dbar",   growing)
    col3.metric("Total cells with coverage",      total)

# ── Tab 2: Basin Summary ───────────────────────────────────────────────────────
with tab2:
    st.subheader("Basin-level Summary")

    fig2 = px.bar(
        basin.sort_values("median_delta"),
        x="median_delta", y="basin", orientation="h",
        color="median_delta",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        labels={"median_delta": "Median Δ Habitable Thickness (dbar)", "basin": ""},
        text="median_delta",
    )
    fig2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig2.update_layout(coloraxis_showscale=False, height=400, margin=dict(l=20, r=60, t=20, b=40))
    st.plotly_chart(fig2, use_container_width=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(
            basin.rename(columns={
                "basin": "Basin",
                "median_delta": "Median Δ (dbar)",
                "pct_shrinking": "% Shrinking",
                "pct_growing": "% Growing",
                "n_cells": "Grid Cells",
            }).style.format({
                "Median Δ (dbar)": "{:.2f}",
                "% Shrinking": "{:.1f}%",
                "% Growing": "{:.1f}%",
            }),
            use_container_width=True, hide_index=True,
        )

# ── Tab 3: Model ───────────────────────────────────────────────────────────────
with tab3:
    st.subheader("XGBoost Model")

    r2   = list(metrics["r2"].values())[0]
    rmse = list(metrics["rmse"].values())[0]
    split_year = list(metrics["split_year"].values())[0]
    n_train    = list(metrics["n_train"].values())[0]
    n_test     = list(metrics["n_test"].values())[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²",         f"{r2:.4f}")
    c2.metric("RMSE",       f"{rmse:.1f} dbar")
    c3.metric("Train profiles", f"{n_train:,}")
    c4.metric("Test profiles",  f"{n_test:,}  (>{split_year})")

    st.markdown("---")
    st.subheader("Feature Importance")

    fig3 = px.bar(
        fi, x="importance", y="feature", orientation="h",
        color="importance", color_continuous_scale="Blues",
        labels={"importance": "Importance (gain)", "feature": ""},
    )
    fig3.add_vline(
        x=1 / len(fi), line=dict(color="tomato", dash="dash", width=1.5),
        annotation_text="uniform baseline", annotation_position="top right",
    )
    fig3.update_layout(coloraxis_showscale=False, height=380, margin=dict(l=20, r=20, t=20, b=40))
    fig3.update_yaxes(autorange="reversed")
    st.plotly_chart(fig3, use_container_width=True)
