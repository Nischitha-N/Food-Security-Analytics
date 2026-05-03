"""
utils.py - Shared utilities: logging, path resolution, common constants.
"""
import os
import logging
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# ── Logging ────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ── Constants ──────────────────────────────────────────────────────────────
REGIONS = [
    "Sub-Saharan Africa", "South Asia", "East Asia",
    "Latin America", "Middle East & North Africa", "North America"
]

REGION_COLORS = {
    "Sub-Saharan Africa":        "#e74c3c",
    "South Asia":                "#e67e22",
    "East Asia":                 "#3498db",
    "Latin America":             "#2ecc71",
    "Middle East & North Africa":"#9b59b6",
    "North America":             "#1abc9c"
}

CRISIS_YEARS = {2008: "Food Price Crisis", 2011: "Arab Spring / Drought",
                2020: "COVID-19 Pandemic",  2022: "Ukraine War / Inflation"}

# ── Helpers ────────────────────────────────────────────────────────────────
def data_path(filename: str) -> str:
    """Return absolute path to a file in data/."""
    return str(DATA_DIR / filename)


def ensure_data_exists() -> bool:
    """Return True if all required CSVs are present."""
    required = [
        "fao_hunger_data.csv",
        "fao_food_production.csv",
        "wb_food_prices.csv",
        "wb_nutrition.csv",
        "wb_gdp.csv"
    ]
    return all((DATA_DIR / f).exists() for f in required)


def fmt_number(n: float, decimals: int = 1) -> str:
    """Format large numbers with K/M suffix."""
    if abs(n) >= 1e6:
        return f"{n/1e6:.{decimals}f}M"
    if abs(n) >= 1e3:
        return f"{n/1e3:.{decimals}f}K"
    return f"{n:.{decimals}f}"
