"""
preprocessing.py - Load, clean, normalize, and merge all datasets.
All functions return clean Pandas DataFrames ready for analysis.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from src.utils import get_logger, data_path, ensure_data_exists

log = get_logger("preprocessing")


# ── Loaders ────────────────────────────────────────────────────────────────

def load_hunger() -> pd.DataFrame:
    """Load FAO undernourishment data."""
    df = pd.read_csv(data_path("fao_hunger_data.csv"))
    df = _clean_basics(df)
    df["Year"] = df["Year"].astype(int)
    # Fill missing values with country median
    df["Prevalence_of_Undernourishment_pct"] = (
        df.groupby("Country")["Prevalence_of_Undernourishment_pct"]
        .transform(lambda x: x.fillna(x.median()))
    )
    log.info(f"Hunger data: {df.shape}")
    return df


def load_production() -> pd.DataFrame:
    """Load FAO food production data."""
    df = pd.read_csv(data_path("fao_food_production.csv"))
    df = _clean_basics(df)
    df["Year"] = df["Year"].astype(int)
    log.info(f"Production data: {df.shape}")
    return df


def load_prices() -> pd.DataFrame:
    """Load World Bank food price data."""
    df = pd.read_csv(data_path("wb_food_prices.csv"))
    df = _clean_basics(df)
    df["Year"] = df["Year"].astype(int)
    df["Month"] = df["Month"].astype(int)
    df["Date"] = pd.to_datetime(df["Date"])
    # Remove extreme outliers (beyond 3 sigma per item)
    # NOTE: Pandas 2.2+ drops groupby key cols in apply — use transform instead
    col = "Price_USD_per_kg"
    grp = df.groupby("Food_Item")[col]
    mean = grp.transform("mean")
    std  = grp.transform("std").fillna(0)
    df = df[(df[col] >= mean - 3 * std) & (df[col] <= mean + 3 * std)]
    log.info(f"Price data: {df.shape}")
    return df


def load_nutrition() -> pd.DataFrame:
    """Load World Bank nutrition indicators."""
    df = pd.read_csv(data_path("wb_nutrition.csv"))
    df = _clean_basics(df)
    df["Year"] = df["Year"].astype(int)
    log.info(f"Nutrition data: {df.shape}")
    return df


def load_gdp() -> pd.DataFrame:
    """Load World Bank GDP per capita data."""
    df = pd.read_csv(data_path("wb_gdp.csv"))
    df = _clean_basics(df)
    df["Year"] = df["Year"].astype(int)
    log.info(f"GDP data: {df.shape}")
    return df


# ── Merged / enriched datasets ─────────────────────────────────────────────

def load_master_dataset() -> pd.DataFrame:
    """
    Merge hunger + nutrition + GDP into one wide-format DataFrame.
    One row = (Country, Year).
    """
    hunger = load_hunger()
    nutrition = load_nutrition()
    gdp = load_gdp()

    base = hunger.merge(
        nutrition.drop(columns=["Region"], errors="ignore"),
        on=["Country", "Year"], how="left"
    )
    base = base.merge(
        gdp.drop(columns=["Region"], errors="ignore"),
        on=["Country", "Year"], how="left"
    )

    # Composite Food Security Index (0–100, lower = worse)
    scaler = MinMaxScaler()
    risk_cols = [
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "Wasting_pct", "Anemia_prevalence_pct"
    ]
    available = [c for c in risk_cols if c in base.columns]
    if available:
        normed = scaler.fit_transform(base[available].fillna(0))
        base["Risk_Score"] = normed.mean(axis=1) * 100  # 0=safe, 100=worst

    log.info(f"Master dataset: {base.shape}")
    return base


def load_latest_snapshot(year: int = 2023) -> pd.DataFrame:
    """Return latest-year snapshot for clustering / choropleth."""
    master = load_master_dataset()
    snap = master[master["Year"] == master["Year"].max()].copy()
    return snap


# ── Private helpers ────────────────────────────────────────────────────────

def _clean_basics(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from string cols, drop full duplicates."""
    str_cols = df.select_dtypes("object").columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())
    df = df.drop_duplicates()
    return df


def _remove_outliers(df: pd.DataFrame, col: str = "Price_USD_per_kg",
                     sigma: float = 3.0) -> pd.DataFrame:
    if col not in df.columns:
        return df
    mean, std = df[col].mean(), df[col].std()
    return df[(df[col] >= mean - sigma * std) & (df[col] <= mean + sigma * std)]


def normalize_column(series: pd.Series) -> pd.Series:
    """Min-max normalize a Series to [0, 1]."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return series * 0
    return (series - mn) / (mx - mn)
