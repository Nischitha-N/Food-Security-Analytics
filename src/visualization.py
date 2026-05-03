"""
visualization.py - All Plotly chart builders used by the Streamlit dashboard.
Each function returns a plotly Figure object.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.utils import REGION_COLORS, CRISIS_YEARS


# ── Palette ────────────────────────────────────────────────────────────────
RISK_COLORS = {
    "Critical Risk": "#c0392b",
    "High Risk":     "#e67e22",
    "Moderate Risk": "#f1c40f",
    "Low Risk":      "#27ae60"
}

TEMPLATE = "plotly_dark"
USD_TO_INR = 83.5  # 1 USD = 83.5 INR (approximate)


# ═══════════════════════════════════════════════════════════════════════════
# Hunger Visualizations
# ═══════════════════════════════════════════════════════════════════════════

def chart_global_hunger_trend(trend_df: pd.DataFrame) -> go.Figure:
    """Line chart: global average hunger % over years with crisis markers."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend_df["Year"], y=trend_df["Avg_Hunger_pct"],
        mode="lines+markers", name="Avg Hunger %",
        line=dict(color="#e74c3c", width=3),
        marker=dict(size=6)
    ))
    # Shade crisis years
    for yr, label in CRISIS_YEARS.items():
        fig.add_vrect(x0=yr - 0.4, x1=yr + 0.4,
                      fillcolor="rgba(231,76,60,0.15)", line_width=0,
                      annotation_text=label, annotation_position="top left",
                      annotation_font_size=9)
    fig.update_layout(
        title="Global Hunger Trend (2000–2023)",
        xaxis_title="Year", yaxis_title="Avg Undernourishment (%)",
        template=TEMPLATE, height=400
    )
    return fig


def chart_hunger_by_region(region_df: pd.DataFrame) -> go.Figure:
    """Multi-line chart: hunger trend per region."""
    fig = px.line(
        region_df, x="Year", y="Avg_Hunger_pct",
        color="Region", color_discrete_map=REGION_COLORS,
        markers=True, title="Hunger Trend by Region"
    )
    fig.update_layout(template=TEMPLATE, height=420, yaxis_title="Avg Hunger %")
    return fig


def chart_top_hungry_countries(country_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar: top food-insecure countries."""
    df = country_df.sort_values("Prevalence_of_Undernourishment_pct")
    fig = px.bar(
        df, x="Prevalence_of_Undernourishment_pct", y="Country",
        color="Region", color_discrete_map=REGION_COLORS,
        orientation="h",
        title="Top Countries by Undernourishment Rate (Latest Year)",
        labels={"Prevalence_of_Undernourishment_pct": "Undernourishment (%)"}
    )
    fig.update_layout(template=TEMPLATE, height=500, showlegend=True)
    return fig


def chart_country_hunger_trend(df: pd.DataFrame, country: str) -> go.Figure:
    """Area chart for single country hunger trend."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Prevalence_of_Undernourishment_pct"],
        fill="tozeroy", mode="lines+markers",
        name=country, line=dict(color="#e74c3c", width=2)
    ))
    fig.update_layout(
        title=f"Hunger Trend: {country}",
        xaxis_title="Year", yaxis_title="Undernourishment (%)",
        template=TEMPLATE, height=380
    )
    return fig


def chart_hunger_improvement(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Bar chart showing countries with most/least improvement."""
    best = df.nsmallest(top_n // 2, "Change_pct_pts")
    worst = df.nlargest(top_n // 2, "Change_pct_pts")
    combined = pd.concat([best, worst]).drop_duplicates("Country")
    combined["Color"] = combined["Change_pct_pts"].apply(
        lambda x: "#27ae60" if x < 0 else "#e74c3c"
    )
    fig = px.bar(
        combined.sort_values("Change_pct_pts"),
        x="Change_pct_pts", y="Country", orientation="h",
        color="Color", color_discrete_map="identity",
        title="Hunger Change 2000→Latest (negative = improvement)"
    )
    fig.update_layout(template=TEMPLATE, height=480, showlegend=False,
                      xaxis_title="Change in Hunger % (percentage points)")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Price Visualizations
# ═══════════════════════════════════════════════════════════════════════════

def chart_price_global_trend(price_df: pd.DataFrame) -> go.Figure:
    """Line chart: average global food price over years (INR/kg)."""
    df = price_df.copy()
    df["Avg_Price_INR"] = df["Avg_Price_USD"] * USD_TO_INR
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Avg_Price_INR"],
        mode="lines+markers", name="Avg Price (₹/kg)",
        line=dict(color="#3498db", width=3)
    ))
    for yr, label in CRISIS_YEARS.items():
        fig.add_vrect(x0=yr - 0.4, x1=yr + 0.4,
                      fillcolor="rgba(52,152,219,0.15)", line_width=0,
                      annotation_text=label, annotation_position="top left",
                      annotation_font_size=9)
    fig.update_layout(title="Global Average Food Price Trend",
                      xaxis_title="Year", yaxis_title="Price (₹/kg)",
                      template=TEMPLATE, height=400)
    return fig


def chart_price_by_item(item_df: pd.DataFrame) -> go.Figure:
    """Multi-line: price per food item over years (INR/kg)."""
    df = item_df.copy()
    df["Avg_Price_INR"] = df["Avg_Price_USD"] * USD_TO_INR
    fig = px.line(
        df, x="Year", y="Avg_Price_INR", color="Food_Item",
        markers=True, title="Price Trends by Food Item"
    )
    fig.update_layout(template=TEMPLATE, height=420, yaxis_title="Avg Price (₹/kg)")
    return fig


def chart_price_volatility(vol_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar: top volatile country+item combos."""
    df = vol_df.head(top_n).copy()
    df["Label"] = df["Country"] + " – " + df["Food_Item"]
    fig = px.bar(
        df.sort_values("Volatility_CV"),
        x="Volatility_CV", y="Label", orientation="h",
        title=f"Top {top_n} Price-Volatile Country–Item Pairs",
        color="Volatility_CV", color_continuous_scale="Reds"
    )
    fig.update_layout(template=TEMPLATE, height=500,
                      xaxis_title="Coefficient of Variation (CV)",
                      coloraxis_showscale=False)
    return fig


def chart_price_country_trend(df: pd.DataFrame, country: str, item: str) -> go.Figure:
    """Monthly price series for one country + item (INR/kg)."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No data for {country} – {item}", template=TEMPLATE)
        return fig
    df = df.copy()
    df["Price_INR_per_kg"] = df["Price_USD_per_kg"] * USD_TO_INR
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Price_INR_per_kg"],
        mode="lines", name=item,
        line=dict(color="#9b59b6", width=2)
    ))
    fig.update_layout(
        title=f"Price Trend: {item} in {country}",
        xaxis_title="Date", yaxis_title="Price (₹/kg)",
        template=TEMPLATE, height=380
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Nutrition Visualizations
# ═══════════════════════════════════════════════════════════════════════════

def chart_nutrition_regional_bar(region_df: pd.DataFrame) -> go.Figure:
    """Grouped bar: nutrition indicators by region."""
    indicators = ["Stunting_pct", "Wasting_pct", "Anemia_prevalence_pct",
                  "Vitamin_A_deficiency_pct"]
    available = [c for c in indicators if c in region_df.columns]
    melted = region_df.melt(id_vars="Region", value_vars=available,
                            var_name="Indicator", value_name="Value")
    nice = {
        "Stunting_pct": "Stunting",
        "Wasting_pct": "Wasting",
        "Anemia_prevalence_pct": "Anemia",
        "Vitamin_A_deficiency_pct": "Vitamin A Def."
    }
    melted["Indicator"] = melted["Indicator"].map(nice)
    fig = px.bar(melted, x="Region", y="Value", color="Indicator",
                 barmode="group", title="Nutrition Deficiency by Region")
    fig.update_layout(template=TEMPLATE, height=450,
                      yaxis_title="Prevalence (%)",
                      xaxis_tickangle=-20)
    return fig


def chart_nutrition_radar(indicators: dict, country: str) -> go.Figure:
    """Radar/spider chart for single country nutrition profile."""
    if not indicators:
        fig = go.Figure()
        fig.update_layout(title=f"No data for {country}", template=TEMPLATE)
        return fig
    cats = list(indicators.keys())
    vals = list(indicators.values())
    cats_closed = cats + [cats[0]]
    vals_closed = vals + [vals[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals_closed, theta=cats_closed,
        fill="toself", name=country,
        line=dict(color="#e74c3c")
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 60])),
        title=f"Nutrition Risk Profile: {country}",
        template=TEMPLATE, height=420
    )
    return fig


def chart_nutrition_trend(df: pd.DataFrame, country: str, indicator: str) -> go.Figure:
    """Line chart for single nutrition indicator in one country."""
    nice = indicator.replace("_pct", "").replace("_", " ")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df[indicator],
        mode="lines+markers", name=nice,
        line=dict(color="#2ecc71", width=2)
    ))
    fig.update_layout(
        title=f"{nice} Trend: {country}",
        xaxis_title="Year", yaxis_title=f"{nice} (%)",
        template=TEMPLATE, height=380
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Clustering / Risk Visualizations
# ═══════════════════════════════════════════════════════════════════════════

def chart_cluster_scatter(cluster_df: pd.DataFrame) -> go.Figure:
    """Scatter: GDP per capita vs Undernourishment, colored by cluster (GDP in INR)."""
    if "GDP_per_capita_USD" not in cluster_df.columns:
        return go.Figure()
    df = cluster_df.copy()
    df["GDP_per_capita_INR"] = df["GDP_per_capita_USD"] * USD_TO_INR
    fig = px.scatter(
        df,
        x="GDP_per_capita_INR",
        y="Prevalence_of_Undernourishment_pct",
        color="Risk_Label",
        color_discrete_map=RISK_COLORS,
        hover_name="Country",
        size="Stunting_pct" if "Stunting_pct" in df.columns else None,
        log_x=True,
        title="Food Insecurity Clusters: GDP vs Hunger Rate"
    )
    fig.update_layout(template=TEMPLATE, height=480,
                      xaxis_title="GDP per Capita (₹, log scale)",
                      yaxis_title="Undernourishment (%)")
    return fig


def chart_risk_heatmap(master_df: pd.DataFrame) -> go.Figure:
    """Heatmap: region × year average hunger rate."""
    pivot = (
        master_df.groupby(["Region", "Year"])
        ["Prevalence_of_Undernourishment_pct"]
        .mean()
        .reset_index()
        .pivot(index="Region", columns="Year",
               values="Prevalence_of_Undernourishment_pct")
    )
    fig = px.imshow(
        pivot, color_continuous_scale="Reds",
        title="Hunger Rate Heatmap: Region × Year",
        labels=dict(color="Hunger %")
    )
    fig.update_layout(template=TEMPLATE, height=380)
    return fig


def chart_scorecard_table(scorecard_df: pd.DataFrame) -> go.Figure:
    """Styled table for food security scorecard."""
    cols_show = [c for c in [
        "Country", "Region", "Risk_Label",
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "Wasting_pct",
        "GDP_per_capita_USD", "Risk_Score"
    ] if c in scorecard_df.columns]

    display_df = scorecard_df[cols_show].head(30)

    cell_colors = []
    if "Risk_Label" in display_df.columns:
        row_colors = display_df["Risk_Label"].map(
            lambda v: RISK_COLORS.get(v, "#2c3e50")
        ).tolist()
        # Make all cells same color per row based on risk
        cell_colors = [row_colors] * len(cols_show)

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=[c.replace("_", " ") for c in cols_show],
            fill_color="#1a252f", font=dict(color="white", size=11),
            align="left"
        ),
        cells=dict(
            values=[display_df[c].round(2) if display_df[c].dtype in [float] else display_df[c]
                    for c in cols_show],
            fill_color="#2c3e50",
            font=dict(color="white", size=10),
            align="left", height=25
        )
    )])
    fig.update_layout(title="Food Security Scorecard (Top 30 At-Risk Countries)",
                      template=TEMPLATE, height=600)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Production Visualizations
# ═══════════════════════════════════════════════════════════════════════════

def chart_production_trend(prod_df: pd.DataFrame) -> go.Figure:
    """Line chart: global production by year."""
    fig = px.line(prod_df, x="Year", y="Total_Production_1000MT",
                  title="Global Food Production Trend",
                  markers=True,
                  color_discrete_sequence=["#2ecc71"])
    fig.update_layout(template=TEMPLATE, height=380,
                      yaxis_title="Production (1000 MT)")
    return fig


def chart_production_by_crop(crop_df: pd.DataFrame) -> go.Figure:
    """Stacked area chart: production by crop."""
    fig = px.area(crop_df, x="Year", y="Production_1000MT",
                  color="Crop", title="Production by Crop Over Time")
    fig.update_layout(template=TEMPLATE, height=420,
                      yaxis_title="Production (1000 MT)")
    return fig


def chart_top_producers(prod_rank_df: pd.DataFrame) -> go.Figure:
    """Bar: top food producers."""
    df = prod_rank_df.head(15).copy()
    # Column may be named Production_1000MT or Total_Production_1000MT
    x_col = "Total_Production_1000MT" if "Total_Production_1000MT" in df.columns else "Production_1000MT"
    fig = px.bar(df, x=x_col, y="Country",
                 orientation="h",
                 title="Top Food Producing Countries (Latest Year)",
                 color=x_col,
                 color_continuous_scale="Greens")
    fig.update_layout(template=TEMPLATE, height=480,
                      xaxis_title="Total Production (1000 MT)",
                      coloraxis_showscale=False)
    return fig
