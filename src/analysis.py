"""
analysis.py - Core analytics: hunger trends, price analysis,
              nutrition deficiency, clustering, risk ranking.
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from src.utils import get_logger

log = get_logger("analysis")


# ═══════════════════════════════════════════════════════════════════════════
# A. Hunger Trend Analysis
# ═══════════════════════════════════════════════════════════════════════════

def hunger_global_trend(hunger_df: pd.DataFrame) -> pd.DataFrame:
    """
    Global average undernourishment % by year.
    Returns DataFrame with columns: Year, Avg_Hunger_pct, Total_Undernourished.
    """
    trend = (
        hunger_df.groupby("Year")
        .agg(
            Avg_Hunger_pct=("Prevalence_of_Undernourishment_pct", "mean"),
            Total_Undernourished=("Number_Undernourished_millions", "sum")
        )
        .reset_index()
    )
    return trend


def hunger_by_region(hunger_df: pd.DataFrame) -> pd.DataFrame:
    """Average undernourishment % grouped by Region + Year."""
    return (
        hunger_df.groupby(["Region", "Year"])
        ["Prevalence_of_Undernourishment_pct"]
        .mean()
        .reset_index()
        .rename(columns={"Prevalence_of_Undernourishment_pct": "Avg_Hunger_pct"})
    )


def hunger_country_latest(hunger_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Top-N most food-insecure countries in latest year."""
    latest_year = hunger_df["Year"].max()
    df = hunger_df[hunger_df["Year"] == latest_year].copy()
    df = df.nlargest(top_n, "Prevalence_of_Undernourishment_pct")
    return df[["Country", "Region", "Prevalence_of_Undernourishment_pct",
               "Number_Undernourished_millions"]]


def hunger_country_trend(hunger_df: pd.DataFrame, country: str) -> pd.DataFrame:
    """Single-country hunger trend over all years."""
    return hunger_df[hunger_df["Country"] == country].sort_values("Year")


def hunger_improvement(hunger_df: pd.DataFrame) -> pd.DataFrame:
    """
    Countries ranked by % improvement from 2000 to latest year.
    Positive = improved (hunger fell), negative = worsened.
    """
    first_year = hunger_df["Year"].min()
    last_year  = hunger_df["Year"].max()
    col = "Prevalence_of_Undernourishment_pct"

    base = hunger_df[hunger_df["Year"] == first_year][["Country", col]].rename(columns={col: "Base"})
    late = hunger_df[hunger_df["Year"] == last_year][["Country", col]].rename(columns={col: "Latest"})

    df = base.merge(late, on="Country")
    df["Change_pct_pts"] = df["Latest"] - df["Base"]
    df["Improved"] = df["Change_pct_pts"] < 0
    return df.sort_values("Change_pct_pts")


# ═══════════════════════════════════════════════════════════════════════════
# B. Food Price Analysis
# ═══════════════════════════════════════════════════════════════════════════

def price_global_trend(price_df: pd.DataFrame) -> pd.DataFrame:
    """Average price per kg by year across all items and countries."""
    return (
        price_df.groupby("Year")
        ["Price_USD_per_kg"]
        .mean()
        .reset_index()
        .rename(columns={"Price_USD_per_kg": "Avg_Price_USD"})
    )


def price_by_item_year(price_df: pd.DataFrame) -> pd.DataFrame:
    """Average annual price per food item."""
    return (
        price_df.groupby(["Food_Item", "Year"])
        ["Price_USD_per_kg"]
        .mean()
        .reset_index()
        .rename(columns={"Price_USD_per_kg": "Avg_Price_USD"})
    )


def price_volatility(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Price volatility (CV = std/mean) per country × food item.
    High CV = volatile prices = food insecurity risk.
    """
    grp = price_df.groupby(["Country", "Food_Item"])["Price_USD_per_kg"]
    vol = (grp.std() / grp.mean()).reset_index()
    vol.columns = ["Country", "Food_Item", "Volatility_CV"]
    return vol.sort_values("Volatility_CV", ascending=False)


def price_country_trend(price_df: pd.DataFrame, country: str,
                        item: str = "Rice") -> pd.DataFrame:
    """Monthly price trend for one country + food item."""
    df = price_df[(price_df["Country"] == country) & (price_df["Food_Item"] == item)]
    return df.sort_values("Date")[["Date", "Year", "Month", "Price_USD_per_kg"]]


def price_crisis_comparison(price_df: pd.DataFrame,
                             crisis_years: list = [2008, 2011, 2020, 2022]) -> pd.DataFrame:
    """Compare average price in crisis years vs surrounding years."""
    df = price_df.groupby("Year")["Price_USD_per_kg"].mean().reset_index()
    df["Is_Crisis"] = df["Year"].isin(crisis_years)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# C. Nutrition Deficiency Detection
# ═══════════════════════════════════════════════════════════════════════════

def nutrition_by_region(nutrition_df: pd.DataFrame, year: int = None) -> pd.DataFrame:
    """Average nutrition indicators by region (optionally filtered by year)."""
    df = nutrition_df if year is None else nutrition_df[nutrition_df["Year"] == year]
    return (
        df.groupby("Region")
        [["Stunting_pct", "Wasting_pct", "Anemia_prevalence_pct",
          "Vitamin_A_deficiency_pct", "Access_to_safe_water_pct"]]
        .mean()
        .reset_index()
    )


def nutrition_radar(nutrition_df: pd.DataFrame, country: str,
                    year: int = None) -> dict:
    """Return nutrition indicators for one country as dict (for radar chart)."""
    df = nutrition_df[nutrition_df["Country"] == country]
    if year:
        df = df[df["Year"] == year]
    else:
        df = df[df["Year"] == df["Year"].max()]
    if df.empty:
        return {}
    row = df.iloc[0]
    return {
        "Stunting": row.get("Stunting_pct", 0),
        "Wasting": row.get("Wasting_pct", 0),
        "Anemia": row.get("Anemia_prevalence_pct", 0),
        "Vitamin A Def.": row.get("Vitamin_A_deficiency_pct", 0),
        "Unsafe Water": 100 - row.get("Access_to_safe_water_pct", 100)
    }


def nutrition_trend(nutrition_df: pd.DataFrame, country: str,
                    indicator: str) -> pd.DataFrame:
    """Trend of one nutrition indicator for one country."""
    return (
        nutrition_df[nutrition_df["Country"] == country]
        [["Year", indicator]]
        .sort_values("Year")
        .dropna()
    )


# ═══════════════════════════════════════════════════════════════════════════
# D. Clustering – High-Risk Region Identification
# ═══════════════════════════════════════════════════════════════════════════

CLUSTER_FEATURES = [
    "Prevalence_of_Undernourishment_pct",
    "Stunting_pct", "Wasting_pct",
    "Anemia_prevalence_pct",
    "GDP_per_capita_USD"
]

CLUSTER_LABELS = {
    0: "Critical Risk",
    1: "High Risk",
    2: "Moderate Risk",
    3: "Low Risk"
}


def cluster_countries(master_df: pd.DataFrame,
                      n_clusters: int = 4,
                      year: int = None) -> pd.DataFrame:
    """
    K-Means clustering on latest-year snapshot.
    Assigns each country a risk cluster (0=worst, n-1=best).
    Returns DataFrame with Country, Region, cluster features, Cluster, Risk_Label.
    """
    if year is None:
        year = master_df["Year"].max()

    snap = master_df[master_df["Year"] == year].copy()

    available = [c for c in CLUSTER_FEATURES if c in snap.columns]
    feature_df = snap[available].copy()

    # Impute + scale
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()
    X = scaler.fit_transform(imputer.fit_transform(feature_df))

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    snap["Cluster"] = km.fit_predict(X)

    # Re-label: cluster 0 = highest mean hunger (worst)
    cluster_hunger = (
        snap.groupby("Cluster")["Prevalence_of_Undernourishment_pct"]
        .mean()
        .sort_values(ascending=False)
    )
    rank_map = {old: new for new, old in enumerate(cluster_hunger.index)}
    snap["Cluster"] = snap["Cluster"].map(rank_map)
    snap["Risk_Label"] = snap["Cluster"].map(
        {i: CLUSTER_LABELS.get(i, f"Cluster {i}") for i in range(n_clusters)}
    )

    cols = ["Country", "Region", "Cluster", "Risk_Label"] + available
    return snap[[c for c in cols if c in snap.columns]].sort_values("Cluster")


def top_risk_countries(cluster_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Countries in worst cluster, sorted by undernourishment."""
    worst = cluster_df["Cluster"].min()
    return cluster_df[cluster_df["Cluster"] == worst].nlargest(
        top_n, "Prevalence_of_Undernourishment_pct"
    )


# ═══════════════════════════════════════════════════════════════════════════
# E. Production Analysis
# ═══════════════════════════════════════════════════════════════════════════

def production_global_trend(prod_df: pd.DataFrame) -> pd.DataFrame:
    """Total world production by year."""
    return (
        prod_df.groupby("Year")["Production_1000MT"]
        .sum()
        .reset_index()
        .rename(columns={"Production_1000MT": "Total_Production_1000MT"})
    )


def production_by_crop(prod_df: pd.DataFrame) -> pd.DataFrame:
    """Production by crop and year."""
    return (
        prod_df.groupby(["Crop", "Year"])["Production_1000MT"]
        .sum()
        .reset_index()
    )


def production_country_rank(prod_df: pd.DataFrame, year: int = None) -> pd.DataFrame:
    """Top producers in a given year."""
    if year is None:
        year = prod_df["Year"].max()
    return (
        prod_df[prod_df["Year"] == year]
        .groupby("Country")["Production_1000MT"]
        .sum()
        .reset_index()
        .sort_values("Production_1000MT", ascending=False)
    )


# ═══════════════════════════════════════════════════════════════════════════
# F. Composite Food Security Scoring
# ═══════════════════════════════════════════════════════════════════════════

def food_security_scorecard(master_df: pd.DataFrame) -> pd.DataFrame:
    """
    Latest-year per-country scorecard combining hunger, nutrition, GDP.
    Risk_Score 0–100 (100 = most at risk).
    """
    latest = master_df[master_df["Year"] == master_df["Year"].max()].copy()
    cols_show = [
        "Country", "Region",
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "Wasting_pct",
        "Anemia_prevalence_pct",
        "GDP_per_capita_USD",
        "Risk_Score"
    ]
    available = [c for c in cols_show if c in latest.columns]
    return latest[available].sort_values("Risk_Score", ascending=False).reset_index(drop=True)
