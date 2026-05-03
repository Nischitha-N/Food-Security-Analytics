"""
generate_data.py - Creates realistic sample datasets mimicking FAO & World Bank data.
Run once to populate data/ folder before launching app.
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

COUNTRIES = [
    "India", "China", "Nigeria", "Ethiopia", "Bangladesh",
    "Pakistan", "Democratic Republic of Congo", "Indonesia",
    "United States", "Brazil", "Sudan", "Somalia", "Yemen",
    "Afghanistan", "Haiti", "Zimbabwe", "Kenya", "Tanzania",
    "Uganda", "Mozambique", "Madagascar", "Chad", "Niger",
    "Mali", "Burkina Faso", "Cambodia", "Myanmar", "Nepal",
    "Bolivia", "Guatemala"
]

YEARS = list(range(2000, 2024))

REGIONS = {
    "India": "South Asia", "China": "East Asia", "Nigeria": "Sub-Saharan Africa",
    "Ethiopia": "Sub-Saharan Africa", "Bangladesh": "South Asia",
    "Pakistan": "South Asia", "Democratic Republic of Congo": "Sub-Saharan Africa",
    "Indonesia": "East Asia", "United States": "North America",
    "Brazil": "Latin America", "Sudan": "Sub-Saharan Africa",
    "Somalia": "Sub-Saharan Africa", "Yemen": "Middle East & North Africa",
    "Afghanistan": "South Asia", "Haiti": "Latin America",
    "Zimbabwe": "Sub-Saharan Africa", "Kenya": "Sub-Saharan Africa",
    "Tanzania": "Sub-Saharan Africa", "Uganda": "Sub-Saharan Africa",
    "Mozambique": "Sub-Saharan Africa", "Madagascar": "Sub-Saharan Africa",
    "Chad": "Sub-Saharan Africa", "Niger": "Sub-Saharan Africa",
    "Mali": "Sub-Saharan Africa", "Burkina Faso": "Sub-Saharan Africa",
    "Cambodia": "East Asia", "Myanmar": "East Asia",
    "Nepal": "South Asia", "Bolivia": "Latin America", "Guatemala": "Latin America"
}

# Base hunger rates (%) per country - higher = worse food security
BASE_HUNGER = {
    "India": 16, "China": 8, "Nigeria": 22, "Ethiopia": 30, "Bangladesh": 18,
    "Pakistan": 19, "Democratic Republic of Congo": 42, "Indonesia": 12,
    "United States": 2, "Brazil": 6, "Sudan": 35, "Somalia": 48,
    "Yemen": 38, "Afghanistan": 40, "Haiti": 45, "Zimbabwe": 28,
    "Kenya": 24, "Tanzania": 27, "Uganda": 30, "Mozambique": 36,
    "Madagascar": 40, "Chad": 44, "Niger": 46, "Mali": 30,
    "Burkina Faso": 27, "Cambodia": 14, "Myanmar": 15,
    "Nepal": 20, "Bolivia": 13, "Guatemala": 15
}


def make_hunger_data():
    rows = []
    for country in COUNTRIES:
        base = BASE_HUNGER[country]
        for year in YEARS:
            # General downward trend + noise + crisis bumps
            trend = -0.4 * (year - 2000)
            noise = np.random.normal(0, 1.5)
            crisis = 3 if year in [2008, 2011, 2020, 2022] else 0
            val = max(1, base + trend + noise + crisis)
            rows.append({
                "Country": country,
                "Region": REGIONS[country],
                "Year": year,
                "Prevalence_of_Undernourishment_pct": round(val, 2),
                "Number_Undernourished_millions": round(val * np.random.uniform(0.8, 1.2), 2)
            })
    df = pd.DataFrame(rows)
    df.to_csv("data/fao_hunger_data.csv", index=False)
    print(f"Saved fao_hunger_data.csv ({len(df)} rows)")


def make_food_production_data():
    CROPS = ["Wheat", "Rice", "Maize", "Soybeans", "Vegetables", "Fruits"]
    rows = []
    base_prod = {
        "India": 280, "China": 620, "Nigeria": 45, "Ethiopia": 35,
        "Bangladesh": 55, "Pakistan": 75, "Democratic Republic of Congo": 28,
        "Indonesia": 120, "United States": 850, "Brazil": 550,
        "Sudan": 20, "Somalia": 8, "Yemen": 12, "Afghanistan": 18,
        "Haiti": 5, "Zimbabwe": 15, "Kenya": 40, "Tanzania": 38,
        "Uganda": 35, "Mozambique": 22, "Madagascar": 18, "Chad": 12,
        "Niger": 10, "Mali": 15, "Burkina Faso": 13, "Cambodia": 25,
        "Myanmar": 40, "Nepal": 22, "Bolivia": 35, "Guatemala": 28
    }
    for country in COUNTRIES:
        for year in YEARS:
            for crop in CROPS:
                base = base_prod[country] * np.random.uniform(0.1, 0.3)
                trend = 0.02 * (year - 2000) * base
                noise = np.random.normal(0, base * 0.08)
                prod = max(0.1, base + trend + noise)
                rows.append({
                    "Country": country,
                    "Region": REGIONS[country],
                    "Year": year,
                    "Crop": crop,
                    "Production_1000MT": round(prod, 2),
                    "Yield_kg_per_ha": round(np.random.uniform(1500, 8000), 1)
                })
    df = pd.DataFrame(rows)
    df.to_csv("data/fao_food_production.csv", index=False)
    print(f"Saved fao_food_production.csv ({len(df)} rows)")


def make_food_price_data():
    ITEMS = ["Wheat flour", "Rice", "Maize flour", "Cooking oil", "Beans", "Sugar"]
    rows = []
    for country in COUNTRIES:
        for year in YEARS:
            for month in range(1, 13):
                for item in ITEMS:
                    base_price = np.random.uniform(0.3, 3.5)
                    inflation = 1 + 0.03 * (year - 2000)
                    spike = 1.4 if (year == 2008 and month > 6) or (year == 2022) else 1.0
                    noise = np.random.lognormal(0, 0.1)
                    price = round(base_price * inflation * spike * noise, 3)
                    rows.append({
                        "Country": country,
                        "Region": REGIONS[country],
                        "Year": year,
                        "Month": month,
                        "Date": f"{year}-{month:02d}-01",
                        "Food_Item": item,
                        "Price_USD_per_kg": price
                    })
    df = pd.DataFrame(rows)
    df.to_csv("data/wb_food_prices.csv", index=False)
    print(f"Saved wb_food_prices.csv ({len(df)} rows)")


def make_nutrition_data():
    rows = []
    for country in COUNTRIES:
        base_stunting = BASE_HUNGER[country] * 1.1 + np.random.uniform(-5, 5)
        base_wasting = BASE_HUNGER[country] * 0.5 + np.random.uniform(-3, 3)
        base_anemia = BASE_HUNGER[country] * 1.3 + np.random.uniform(-5, 5)
        for year in YEARS:
            trend = -0.5 * (year - 2000)
            rows.append({
                "Country": country,
                "Region": REGIONS[country],
                "Year": year,
                "Stunting_pct": round(max(1, base_stunting + trend + np.random.normal(0, 1.5)), 2),
                "Wasting_pct": round(max(0.5, base_wasting + trend * 0.5 + np.random.normal(0, 0.8)), 2),
                "Anemia_prevalence_pct": round(max(5, base_anemia + trend * 0.3 + np.random.normal(0, 2)), 2),
                "Vitamin_A_deficiency_pct": round(max(1, BASE_HUNGER[country] * 0.8 + trend * 0.4 + np.random.normal(0, 1.5)), 2),
                "Access_to_safe_water_pct": round(min(99, 40 + (100 - BASE_HUNGER[country]) * 0.6 + (year - 2000) * 0.5 + np.random.normal(0, 2)), 2)
            })
    df = pd.DataFrame(rows)
    df.to_csv("data/wb_nutrition.csv", index=False)
    print(f"Saved wb_nutrition.csv ({len(df)} rows)")


def make_gdp_data():
    rows = []
    gdp_base = {
        "India": 450, "China": 1000, "Nigeria": 300, "Ethiopia": 80,
        "Bangladesh": 200, "Pakistan": 350, "Democratic Republic of Congo": 60,
        "Indonesia": 700, "United States": 35000, "Brazil": 4500,
        "Sudan": 120, "Somalia": 50, "Yemen": 150, "Afghanistan": 80,
        "Haiti": 120, "Zimbabwe": 100, "Kenya": 350, "Tanzania": 250,
        "Uganda": 200, "Mozambique": 130, "Madagascar": 110, "Chad": 90,
        "Niger": 80, "Mali": 100, "Burkina Faso": 105, "Cambodia": 350,
        "Myanmar": 300, "Nepal": 180, "Bolivia": 700, "Guatemala": 800
    }
    for country in COUNTRIES:
        for year in YEARS:
            growth = (1.04 if gdp_base[country] > 500 else 1.06) ** (year - 2000)
            noise = np.random.uniform(0.95, 1.05)
            crisis_hit = 0.95 if year in [2008, 2009, 2020] else 1.0
            gdp = gdp_base[country] * growth * noise * crisis_hit
            rows.append({
                "Country": country,
                "Region": REGIONS[country],
                "Year": year,
                "GDP_per_capita_USD": round(gdp, 2)
            })
    df = pd.DataFrame(rows)
    df.to_csv("data/wb_gdp.csv", index=False)
    print(f"Saved wb_gdp.csv ({len(df)} rows)")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Generating sample datasets...")
    make_hunger_data()
    make_food_production_data()
    make_food_price_data()
    make_nutrition_data()
    make_gdp_data()
    print("\nAll datasets generated successfully!")
    print("Files in data/:")
    for f in os.listdir("data"):
        size = os.path.getsize(f"data/{f}") / 1024
        print(f"  {f}: {size:.1f} KB")
