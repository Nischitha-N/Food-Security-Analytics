"""
app.py - Food Security & Nutrition Analytics Dashboard
Streamlit entry point.  Run: streamlit run app.py
"""
import os
import sys
import subprocess

import streamlit as st
import pandas as pd
import plotly.express as px

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Food Security Analytics",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Ensure project root is on path ────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils import ensure_data_exists, REGIONS, REGION_COLORS, CRISIS_YEARS
import src.preprocessing as prep
import src.analysis as ana
import src.visualization as viz


# ══════════════════════════════════════════════════════════════════════════
# Bootstrap – generate data if missing
# ══════════════════════════════════════════════════════════════════════════

def bootstrap_data():
    if not ensure_data_exists():
        with st.spinner("Generating sample datasets (first run)…"):
            result = subprocess.run(
                [sys.executable, "data/generate_data.py"],
                cwd=ROOT, capture_output=True, text=True
            )
            if result.returncode != 0:
                st.error(f"Data generation failed:\n{result.stderr}")
                st.stop()
        st.success("Sample data generated!")
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════
# Caching – load once per session
# ══════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_all():
    hunger     = prep.load_hunger()
    production = prep.load_production()
    prices     = prep.load_prices()
    nutrition  = prep.load_nutrition()
    master     = prep.load_master_dataset()
    return hunger, production, prices, nutrition, master


# ══════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════

def render_sidebar(hunger, prices, nutrition):
    st.sidebar.title("🌾 Food Security Analytics")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        ["🏠 Overview",
         "🍽️ Hunger Trends",
         "💰 Food Prices",
         "🥦 Nutrition",
         "⚠️ Risk Clusters",
         "🌱 Production",
         "📦 Big Data Pipeline"]
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")

    all_countries = sorted(hunger["Country"].unique().tolist())
    country = st.sidebar.selectbox("Country", all_countries, index=0)

    years = sorted(hunger["Year"].unique().tolist())
    year_range = st.sidebar.slider("Year Range", int(min(years)),
                                    int(max(years)), (2000, 2023))

    food_items = sorted(prices["Food_Item"].unique().tolist())
    food_item = st.sidebar.selectbox("Food Item (Price Chart)", food_items)

    nutrition_indicators = [
        "Stunting_pct", "Wasting_pct",
        "Anemia_prevalence_pct", "Vitamin_A_deficiency_pct",
        "Access_to_safe_water_pct"
    ]
    nut_indicator = st.sidebar.selectbox(
        "Nutrition Indicator (used in Nutrition → Trend tab)",
        [n.replace("_pct", "").replace("_", " ") for n in nutrition_indicators]
    )
    nut_col = nutrition_indicators[
        [n.replace("_pct", "").replace("_", " ") for n in nutrition_indicators]
        .index(nut_indicator)
    ]

    st.sidebar.markdown("---")
    st.sidebar.caption("Data: FAO + World Bank (synthetic sample)")

    return page, country, year_range, food_item, nut_col


# ══════════════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════════════

def page_overview(hunger, production, prices, nutrition, master, year_range):
    st.title("🌾 Food Security & Nutrition Analytics")
    st.markdown(
        "Big Data analytics platform using **FAO** and **World Bank** datasets. "
        "Powered by **Pandas**, **PySpark**, **Scikit-learn**, and **Plotly**."
    )

    # Apply year filter
    hunger_f = hunger[(hunger["Year"] >= year_range[0]) & (hunger["Year"] <= year_range[1])]
    prices_f = prices[(prices["Year"] >= year_range[0]) & (prices["Year"] <= year_range[1])]
    prod_f   = production[(production["Year"] >= year_range[0]) & (production["Year"] <= year_range[1])]

    # ── KPI cards ──────────────────────────────────────────────────────────
    latest_year = int(hunger_f["Year"].max())
    hunger_latest = hunger_f[hunger_f["Year"] == latest_year]

    kpi1 = hunger_latest["Prevalence_of_Undernourishment_pct"].mean()
    kpi2 = hunger_latest["Number_Undernourished_millions"].sum()
    kpi3 = nutrition[nutrition["Year"] == latest_year]["Stunting_pct"].mean()
    kpi4 = len(hunger["Country"].unique())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Global Hunger", f"{kpi1:.1f}%", delta="-0.4%", delta_color="inverse")
    c2.metric("Total Undernourished", f"{kpi2:.0f}M", delta="-12M", delta_color="inverse")
    c3.metric("Avg Child Stunting", f"{kpi3:.1f}%", delta="-0.6%", delta_color="inverse")
    c4.metric("Countries Tracked", str(kpi4))

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        trend = ana.hunger_global_trend(hunger_f)
        st.plotly_chart(viz.chart_global_hunger_trend(trend),
                        use_container_width=True)
    with col2:
        reg = ana.hunger_by_region(hunger_f)
        st.plotly_chart(viz.chart_hunger_by_region(reg),
                        use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        prod_trend = ana.production_global_trend(prod_f)
        st.plotly_chart(viz.chart_production_trend(prod_trend),
                        use_container_width=True)
    with col4:
        price_trend = ana.price_global_trend(prices_f)
        st.plotly_chart(viz.chart_price_global_trend(price_trend),
                        use_container_width=True)

    st.markdown("---")
    st.subheader("Food Security Scorecard")
    scorecard = ana.food_security_scorecard(master)
    st.plotly_chart(viz.chart_scorecard_table(scorecard), use_container_width=True)


def page_hunger(hunger, year_range, country):
    st.title("🍽️ Hunger & Undernourishment Trends")

    filtered = hunger[
        (hunger["Year"] >= year_range[0]) &
        (hunger["Year"] <= year_range[1])
    ]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Global Trend", "Regional Comparison",
        "Country Deep-Dive", "Improvement Ranking"
    ])

    with tab1:
        trend = ana.hunger_global_trend(filtered)
        st.plotly_chart(viz.chart_global_hunger_trend(trend), use_container_width=True)
        st.dataframe(trend, use_container_width=True)

    with tab2:
        reg = ana.hunger_by_region(filtered)
        st.plotly_chart(viz.chart_hunger_by_region(reg), use_container_width=True)
        top = ana.hunger_country_latest(filtered)
        st.subheader("Most Food-Insecure Countries (Latest Year)")
        st.plotly_chart(viz.chart_top_hungry_countries(top), use_container_width=True)

    with tab3:
        st.subheader(f"Country: {country}")
        cdata = ana.hunger_country_trend(filtered, country)
        st.plotly_chart(viz.chart_country_hunger_trend(cdata, country),
                        use_container_width=True)
        st.dataframe(cdata[["Year", "Prevalence_of_Undernourishment_pct",
                              "Number_Undernourished_millions"]],
                     use_container_width=True)

    with tab4:
        impr = ana.hunger_improvement(hunger)
        st.plotly_chart(viz.chart_hunger_improvement(impr), use_container_width=True)
        st.dataframe(impr.head(15), use_container_width=True)


def page_prices(prices, year_range, country, food_item):
    st.title("💰 Food Price Analysis")

    filtered = prices[
        (prices["Year"] >= year_range[0]) &
        (prices["Year"] <= year_range[1])
    ]

    tab1, tab2, tab3 = st.tabs(["Global Trends", "Country Deep-Dive", "Volatility"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            gtrend = ana.price_global_trend(filtered)
            st.plotly_chart(viz.chart_price_global_trend(gtrend), use_container_width=True)
        with col2:
            item_df = ana.price_by_item_year(filtered)
            st.plotly_chart(viz.chart_price_by_item(item_df), use_container_width=True)

    with tab2:
        st.subheader(f"{food_item} prices in {country}")
        st.caption("💱 Prices shown in Indian Rupees (₹). Conversion: 1 USD = ₹83.5")
        ctrend = ana.price_country_trend(filtered, country, food_item)
        st.plotly_chart(viz.chart_price_country_trend(ctrend, country, food_item),
                        use_container_width=True)
        if not ctrend.empty:
            INR = 83.5
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Min Price", f"₹{ctrend['Price_USD_per_kg'].min()*INR:.2f}/kg")
            col_b.metric("Max Price", f"₹{ctrend['Price_USD_per_kg'].max()*INR:.2f}/kg")
            col_c.metric("Avg Price", f"₹{ctrend['Price_USD_per_kg'].mean()*INR:.2f}/kg")

    with tab3:
        vol = ana.price_volatility(filtered)
        st.plotly_chart(viz.chart_price_volatility(vol), use_container_width=True)
        st.dataframe(vol.head(20), use_container_width=True)


def page_nutrition(nutrition, year_range, country, nut_col):
    st.title("🥦 Nutrition Deficiency Analysis")

    filtered = nutrition[
        (nutrition["Year"] >= year_range[0]) &
        (nutrition["Year"] <= year_range[1])
    ]
    latest_year = int(filtered["Year"].max())

    tab1, tab2, tab3 = st.tabs(["Regional Profile", "Country Profile", "Trend"])

    with tab1:
        reg_nut = ana.nutrition_by_region(filtered, year=latest_year)
        st.plotly_chart(viz.chart_nutrition_regional_bar(reg_nut), use_container_width=True)
        st.dataframe(reg_nut, use_container_width=True)

    with tab2:
        st.subheader(f"Nutrition Radar: {country} ({latest_year})")
        radar_data = ana.nutrition_radar(filtered, country, year=latest_year)
        st.plotly_chart(viz.chart_nutrition_radar(radar_data, country),
                        use_container_width=True)
        if radar_data:
            cols = st.columns(len(radar_data))
            for i, (k, v) in enumerate(radar_data.items()):
                cols[i].metric(k, f"{v:.1f}%")

    with tab3:
        st.subheader(f"{nut_col.replace('_pct','').replace('_',' ')} trend: {country}")
        ntrend = ana.nutrition_trend(filtered, country, nut_col)
        if not ntrend.empty:
            st.plotly_chart(
                viz.chart_nutrition_trend(ntrend, country, nut_col),
                use_container_width=True
            )
        else:
            st.info("No data for this selection.")


def page_risk_clusters(master, hunger):
    st.title("⚠️ Food Insecurity Risk Clusters")
    st.markdown(
        "K-Means clustering on hunger, stunting, wasting, anemia, and GDP. "
        "Identifies four risk tiers."
    )

    n_clusters = st.slider("Number of Clusters", 2, 6, 4)
    cluster_df = ana.cluster_countries(master, n_clusters=n_clusters)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(viz.chart_cluster_scatter(cluster_df), use_container_width=True)
    with col2:
        st.subheader("Cluster Distribution")
        dist = cluster_df["Risk_Label"].value_counts().reset_index()
        dist.columns = ["Risk Level", "Countries"]
        st.dataframe(dist, use_container_width=True)

        top_risk = ana.top_risk_countries(cluster_df)
        st.subheader("🚨 Highest-Risk Countries")
        st.dataframe(
            top_risk[["Country", "Region", "Prevalence_of_Undernourishment_pct"]],
            use_container_width=True
        )

    st.markdown("---")
    st.subheader("Risk Heatmap")
    st.plotly_chart(viz.chart_risk_heatmap(master), use_container_width=True)

    st.markdown("---")
    st.subheader("Full Cluster Table")
    show_cols = [c for c in [
        "Country", "Region", "Risk_Label",
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "GDP_per_capita_USD"
    ] if c in cluster_df.columns]
    st.dataframe(cluster_df[show_cols], use_container_width=True)


def page_production(production, year_range):
    st.title("🌱 Food Production Analysis")

    filtered = production[
        (production["Year"] >= year_range[0]) &
        (production["Year"] <= year_range[1])
    ]

    tab1, tab2, tab3 = st.tabs(["Global Trend", "By Crop", "Top Producers"])

    with tab1:
        trend = ana.production_global_trend(filtered)
        st.plotly_chart(viz.chart_production_trend(trend), use_container_width=True)
        st.dataframe(trend, use_container_width=True)

    with tab2:
        crop_df = ana.production_by_crop(filtered)
        st.plotly_chart(viz.chart_production_by_crop(crop_df), use_container_width=True)

    with tab3:
        rank_df = ana.production_country_rank(filtered)
        st.plotly_chart(viz.chart_top_producers(rank_df), use_container_width=True)


def page_spark():
    st.title("📦 Big Data Pipeline (PySpark)")
    st.markdown("""
    PySpark pipeline performs all transformations at scale using distributed computing.

    ### Pipeline Tasks
    | Task | Description |
    |------|-------------|
    | **1** | Hunger aggregation – global + regional trends, YoY window functions |
    | **2** | Price analysis – annual averages, volatility CV, crisis flagging |
    | **3** | Nutrition profiling – regional stats, GDP tier join |
    | **4** | Risk scoring – Spark ML KMeans clustering |
    | **5** | Production analysis – crop trends, top producers, yield improvement |
    """)

    st.markdown("---")
    st.subheader("Run Pipeline")
    st.code("python -m src.spark_pipeline", language="bash")

    if st.button("▶️ Run Spark Pipeline Now", type="primary"):
        with st.spinner("Running PySpark pipeline (this may take 60–120s)…"):
            result = subprocess.run(
                [sys.executable, "-m", "src.spark_pipeline"],
                cwd=ROOT, capture_output=True, text=True
            )
        if result.returncode == 0:
            st.success("✅ Spark pipeline completed!")
            st.code(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
        else:
            st.error("Pipeline failed")
            st.code(result.stderr[-2000:])
            st.info("If PySpark not installed: `pip install pyspark`")

    spark_out = os.path.join(ROOT, "data", "spark_output")
    if os.path.exists(spark_out):
        st.markdown("---")
        st.subheader("Spark Output Files")
        for folder in sorted(os.listdir(spark_out)):
            folder_path = os.path.join(spark_out, folder)
            if os.path.isdir(folder_path):
                csvs = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
                if csvs:
                    csv_path = os.path.join(folder_path, csvs[0])
                    try:
                        df = pd.read_csv(csv_path)
                        with st.expander(f"📄 {folder} ({len(df)} rows)"):
                            st.dataframe(df.head(20), use_container_width=True)
                    except Exception as e:
                        st.warning(f"{folder}: {e}")

    st.markdown("---")
    st.subheader("Architecture")
    st.code("""
[Raw CSV Data]
    │
    ▼
[PySpark Read + Infer Schema]
    │
    ├── Hunger aggregation    → Window functions, groupBy
    ├── Price analysis        → Volatility CV, crisis flags
    ├── Nutrition profiling   → Multi-dataset JOIN, GDP tiers
    ├── Risk scoring          → VectorAssembler → StandardScaler → KMeans
    └── Production analysis   → Crop pivot, yield trends
    │
    ▼
[CSV Output → Streamlit Dashboard]
    """, language="text")


import subprocess  # needed inside page_spark


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    bootstrap_data()

    with st.spinner("Loading datasets…"):
        hunger, production, prices, nutrition, master = load_all()

    page, country, year_range, food_item, nut_col = render_sidebar(
        hunger, prices, nutrition
    )

    if page == "🏠 Overview":
        page_overview(hunger, production, prices, nutrition, master, year_range)
    elif page == "🍽️ Hunger Trends":
        page_hunger(hunger, year_range, country)
    elif page == "💰 Food Prices":
        page_prices(prices, year_range, country, food_item)
    elif page == "🥦 Nutrition":
        page_nutrition(nutrition, year_range, country, nut_col)
    elif page == "⚠️ Risk Clusters":
        page_risk_clusters(master, hunger)
    elif page == "🌱 Production":
        page_production(production, year_range)
    elif page == "📦 Big Data Pipeline":
        page_spark()


if __name__ == "__main__":
    main()
