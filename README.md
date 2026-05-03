# 🌾 Food Security and Nutrition Analytics Using Big Data

A complete Big Data analytics system analyzing global food security trends using
**FAO** and **World Bank** datasets, powered by **PySpark**, **Pandas**, **Scikit-learn**,
and an interactive **Streamlit** dashboard.

---

## 📁 Project Structure

```
food-security-project/
│
├── data/
│   ├── generate_data.py          # Generates synthetic FAO/WB datasets
│   ├── fao_hunger_data.csv       # (auto-generated)
│   ├── fao_food_production.csv   # (auto-generated)
│   ├── wb_food_prices.csv        # (auto-generated)
│   ├── wb_nutrition.csv          # (auto-generated)
│   ├── wb_gdp.csv                # (auto-generated)
│   └── spark_output/             # PySpark pipeline results
│
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Shared helpers, paths, constants
│   ├── preprocessing.py          # Data loading, cleaning, merging
│   ├── analysis.py               # All analytics modules
│   ├── visualization.py          # Plotly chart builders
│   └── spark_pipeline.py        # PySpark big data pipeline
│
├── notebooks/                    # (for Jupyter exploration)
├── app.py                        # Streamlit dashboard entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Requirements

- Python 3.9+
- Java 8 or 11 (required for PySpark)

Check Java:
```bash
java -version
```

Install Java (Ubuntu/Debian):
```bash
sudo apt install openjdk-11-jre-headless
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate sample data (auto-runs on first dashboard launch)
```bash
python data/generate_data.py
```

### 3. Run the Streamlit dashboard
```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## ⚡ PySpark Pipeline

Run the full Big Data pipeline standalone:

```bash
python -m src.spark_pipeline
```

Or trigger it from inside the dashboard via the **⚡ Spark Pipeline** page.

The pipeline runs 5 tasks:
1. **Hunger aggregation** – global/regional trends using window functions
2. **Price analysis** – volatility, crisis year detection
3. **Nutrition profiling** – multi-dataset join, GDP tier classification
4. **Risk scoring** – Spark ML KMeans clustering
5. **Production analysis** – crop trends, yield improvement

Output CSVs saved to `data/spark_output/`.

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, global trends, scorecard |
| 🍽️ Hunger Trends | Global/regional/country hunger analysis |
| 💰 Food Prices | Price trends, volatility, crisis comparison |
| 🥦 Nutrition | Stunting, wasting, anemia radar charts |
| ⚠️ Risk Clusters | K-Means clustering, risk heatmap |
| 🌱 Production | Crop production trends, top producers |
| ⚡ Spark Pipeline | Run and view PySpark pipeline results |

---

## 🗃️ Data Sources

| Dataset | Source | File |
|---------|--------|------|
| Hunger & Undernourishment | FAO (FAOSTAT) | `fao_hunger_data.csv` |
| Food Production | FAO (FAOSTAT) | `fao_food_production.csv` |
| Food Prices | World Bank WFP | `wb_food_prices.csv` |
| Nutrition Indicators | World Bank | `wb_nutrition.csv` |
| GDP per Capita | World Bank | `wb_gdp.csv` |

> **Note:** Sample data is synthetically generated to mimic real FAO/World Bank patterns
> including crisis events (2008 food crisis, 2011 drought, 2020 COVID, 2022 Ukraine war).

---

## 🔬 Analysis Modules

### A. Hunger Trend Analysis
- Global average undernourishment % over time
- Regional comparison with crisis markers
- Country-level deep-dive and improvement ranking

### B. Food Price Analysis
- Annual price trends by food item
- Price volatility (coefficient of variation)
- Crisis year impact comparison

### C. Nutrition Deficiency Detection
- Regional nutrition profiles (stunting, wasting, anemia)
- Country-level radar charts
- Trend analysis per indicator

### D. Risk Cluster Identification
- K-Means clustering on hunger + nutrition + GDP
- Scatter visualization (GDP vs hunger rate)
- Heatmap of hunger intensity by region × year

### E. Food Production Analysis
- Global production trend
- Crop-wise production breakdown
- Top producing countries

---

## 💻 Tech Stack

| Layer | Technology |
|-------|-----------|
| Big Data Processing | PySpark 3.5 |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, Spark ML |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Language | Python 3.9+ |

---

## 🎓 College Project Notes

This project demonstrates:
- **Big Data** principles: distributed processing with PySpark
- **Data Engineering**: pipeline architecture, ETL, data cleaning
- **Machine Learning**: K-Means clustering for risk identification
- **Data Visualization**: interactive dashboards with Plotly + Streamlit
- **Clean Architecture**: modular code, separation of concerns
