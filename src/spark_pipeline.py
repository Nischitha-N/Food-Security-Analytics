"""
spark_pipeline.py - PySpark Big Data pipeline.
Performs transformations, aggregations, and risk scoring at scale.
Run standalone:  python -m src.spark_pipeline
"""
import os
import sys
from pathlib import Path

# ── PySpark import with graceful fallback ──────────────────────────────────
try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window
    from pyspark.ml.feature import VectorAssembler, StandardScaler as SparkScaler
    from pyspark.ml.clustering import KMeans as SparkKMeans
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False

from src.utils import get_logger, data_path, ROOT_DIR

log = get_logger("spark_pipeline")

OUTPUT_DIR = ROOT_DIR / "data" / "spark_output"


def get_spark() -> "SparkSession":
    """Create or retrieve SparkSession."""
    # Java 17+ removed Security Manager — pass flag to suppress error
    os.environ.setdefault(
        "JAVA_TOOL_OPTIONS",
        "-Djava.security.manager=allow"
    )
    spark = (
        SparkSession.builder
        .appName("FoodSecurityAnalytics")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.extraJavaOptions",
                "-Djava.security.manager=allow "
                "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
                "--add-opens=java.base/java.nio=ALL-UNNAMED "
                "--add-opens=java.base/java.lang=ALL-UNNAMED "
                "--add-opens=java.base/java.util=ALL-UNNAMED")
        .config("spark.executor.extraJavaOptions",
                "-Djava.security.manager=allow")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ── Pipeline tasks ─────────────────────────────────────────────────────────

def task_hunger_aggregation(spark):
    """
    Task 1: Compute global and regional hunger stats per year.
    Demonstrates: groupBy, agg, window functions, orderBy.
    """
    log.info("Task 1: Hunger aggregation")
    df = spark.read.csv(data_path("fao_hunger_data.csv"), header=True, inferSchema=True)

    # Global trend
    global_trend = (
        df.groupBy("Year")
        .agg(
            F.round(F.avg("Prevalence_of_Undernourishment_pct"), 3).alias("Avg_Hunger_pct"),
            F.round(F.sum("Number_Undernourished_millions"), 2).alias("Total_Undernourished_M"),
            F.count("*").alias("Num_Countries")
        )
        .orderBy("Year")
    )

    # Regional trend
    regional_trend = (
        df.groupBy("Region", "Year")
        .agg(F.round(F.avg("Prevalence_of_Undernourishment_pct"), 3).alias("Avg_Hunger_pct"))
        .orderBy("Region", "Year")
    )

    # Year-over-year change using window function
    w = Window.partitionBy("Country").orderBy("Year")
    df_yoy = (
        df.withColumn("Prev_Year_Hunger", F.lag("Prevalence_of_Undernourishment_pct", 1).over(w))
          .withColumn("YoY_Change_pct",
                      F.round(F.col("Prevalence_of_Undernourishment_pct") -
                              F.col("Prev_Year_Hunger"), 3))
          .filter(F.col("YoY_Change_pct").isNotNull())
    )

    _save(global_trend,   "hunger_global_trend")
    _save(regional_trend, "hunger_regional_trend")
    _save(df_yoy.select("Country", "Year", "Prevalence_of_Undernourishment_pct",
                        "YoY_Change_pct"), "hunger_yoy_change")

    log.info(f"  Hunger global trend rows: {global_trend.count()}")
    return global_trend, regional_trend


def task_price_analysis(spark):
    """
    Task 2: Price volatility, crisis detection, annual averages.
    Demonstrates: join, window, conditional expressions.
    """
    log.info("Task 2: Price analysis")
    df = spark.read.csv(data_path("wb_food_prices.csv"), header=True, inferSchema=True)

    # Annual average price per item
    annual = (
        df.groupBy("Food_Item", "Year")
        .agg(F.round(F.avg("Price_USD_per_kg"), 4).alias("Avg_Price"),
             F.round(F.stddev("Price_USD_per_kg"), 4).alias("Std_Price"))
        .withColumn("CV", F.round(F.col("Std_Price") / F.col("Avg_Price"), 4))
        .orderBy("Food_Item", "Year")
    )

    # Flag crisis years
    crisis_years = [2008, 2011, 2020, 2022]
    annual_crisis = annual.withColumn(
        "Crisis_Year",
        F.when(F.col("Year").isin(crisis_years), True).otherwise(False)
    )

    # Country-level price volatility
    volatility = (
        df.groupBy("Country", "Food_Item")
        .agg(
            F.round(F.stddev("Price_USD_per_kg") / F.avg("Price_USD_per_kg"), 4).alias("Volatility_CV"),
            F.round(F.avg("Price_USD_per_kg"), 4).alias("Mean_Price")
        )
        .orderBy(F.desc("Volatility_CV"))
    )

    _save(annual_crisis, "price_annual_by_item")
    _save(volatility,    "price_volatility_country")

    log.info(f"  Price annual rows: {annual_crisis.count()}")
    return annual_crisis


def task_nutrition_profiling(spark):
    """
    Task 3: Nutrition deficiency profiles by region.
    Demonstrates: pivot, cross-dataset join, derived columns.
    """
    log.info("Task 3: Nutrition profiling")
    nutrition = spark.read.csv(data_path("wb_nutrition.csv"), header=True, inferSchema=True)
    gdp       = spark.read.csv(data_path("wb_gdp.csv"),       header=True, inferSchema=True)

    joined = nutrition.join(
        gdp.select("Country", "Year", "GDP_per_capita_USD"),
        on=["Country", "Year"], how="left"
    )

    # Classify GDP tier
    joined = joined.withColumn(
        "GDP_Tier",
        F.when(F.col("GDP_per_capita_USD") < 500,  "Low Income")
         .when(F.col("GDP_per_capita_USD") < 3000, "Lower-Middle")
         .when(F.col("GDP_per_capita_USD") < 12000,"Upper-Middle")
         .otherwise("High Income")
    )

    # Regional nutrition averages latest year
    latest_year = joined.agg(F.max("Year")).collect()[0][0]
    regional = (
        joined.filter(F.col("Year") == latest_year)
        .groupBy("Region")
        .agg(
            F.round(F.avg("Stunting_pct"), 2).alias("Avg_Stunting"),
            F.round(F.avg("Wasting_pct"), 2).alias("Avg_Wasting"),
            F.round(F.avg("Anemia_prevalence_pct"), 2).alias("Avg_Anemia"),
            F.round(F.avg("Access_to_safe_water_pct"), 2).alias("Avg_Safe_Water")
        )
    )

    _save(regional, "nutrition_regional_profile")
    log.info(f"  Nutrition regional rows: {regional.count()}")
    return regional


def task_risk_scoring(spark):
    """
    Task 4: Compute composite food insecurity risk score using Spark ML.
    Demonstrates: VectorAssembler, StandardScaler, KMeans clustering.
    """
    log.info("Task 4: Risk scoring with Spark ML")
    hunger    = spark.read.csv(data_path("fao_hunger_data.csv"),  header=True, inferSchema=True)
    nutrition = spark.read.csv(data_path("wb_nutrition.csv"),     header=True, inferSchema=True)
    gdp       = spark.read.csv(data_path("wb_gdp.csv"),           header=True, inferSchema=True)

    latest_year = hunger.agg(F.max("Year")).collect()[0][0]

    # Filter to latest year and join
    h = hunger.filter(F.col("Year") == latest_year).select(
        "Country", "Region",
        "Prevalence_of_Undernourishment_pct"
    )
    n = nutrition.filter(F.col("Year") == latest_year).select(
        "Country", "Stunting_pct", "Wasting_pct", "Anemia_prevalence_pct"
    )
    g = gdp.filter(F.col("Year") == latest_year).select(
        "Country", "GDP_per_capita_USD"
    )

    combined = h.join(n, "Country", "left").join(g, "Country", "left")

    # Feature engineering
    feature_cols = [
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "Wasting_pct",
        "Anemia_prevalence_pct", "GDP_per_capita_USD"
    ]
    combined = combined.dropna(subset=feature_cols)

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler    = SparkScaler(inputCol="features_raw", outputCol="features")
    kmeans    = SparkKMeans(featuresCol="features", k=4, seed=42, maxIter=20)

    assembled  = assembler.transform(combined)
    scaler_mdl = scaler.fit(assembled)
    scaled     = scaler_mdl.transform(assembled)
    km_model   = kmeans.fit(scaled)
    clustered  = km_model.transform(scaled)

    result = clustered.select(
        "Country", "Region",
        "Prevalence_of_Undernourishment_pct",
        "Stunting_pct", "Wasting_pct",
        "GDP_per_capita_USD",
        F.col("prediction").alias("Spark_Cluster")
    ).orderBy("Spark_Cluster", F.desc("Prevalence_of_Undernourishment_pct"))

    _save(result, "risk_clusters_spark")
    log.info(f"  Cluster distribution:")
    result.groupBy("Spark_Cluster").count().show()
    return result


def task_production_analysis(spark):
    """
    Task 5: Production trends and country rankings.
    """
    log.info("Task 5: Production analysis")
    df = spark.read.csv(data_path("fao_food_production.csv"), header=True, inferSchema=True)

    # World production by crop and year
    world_prod = (
        df.groupBy("Crop", "Year")
        .agg(F.round(F.sum("Production_1000MT"), 2).alias("World_Production_1000MT"))
        .orderBy("Crop", "Year")
    )

    # Top producers latest year
    latest = df.agg(F.max("Year")).collect()[0][0]
    top_producers = (
        df.filter(F.col("Year") == latest)
        .groupBy("Country", "Region")
        .agg(F.round(F.sum("Production_1000MT"), 2).alias("Total_Production_1000MT"))
        .orderBy(F.desc("Total_Production_1000MT"))
        .limit(20)
    )

    # Average yield improvement over period
    w = Window.partitionBy("Country", "Crop").orderBy("Year")
    yield_trend = (
        df.withColumn("Prev_Yield", F.lag("Yield_kg_per_ha", 1).over(w))
          .withColumn("Yield_Change", F.col("Yield_kg_per_ha") - F.col("Prev_Yield"))
          .filter(F.col("Yield_Change").isNotNull())
          .groupBy("Country")
          .agg(F.round(F.avg("Yield_Change"), 3).alias("Avg_Annual_Yield_Improvement"))
          .orderBy(F.desc("Avg_Annual_Yield_Improvement"))
    )

    _save(world_prod,   "production_world_by_crop")
    _save(top_producers,"production_top_countries")
    _save(yield_trend,  "production_yield_trend")

    log.info(f"  World production rows: {world_prod.count()}")
    return world_prod


# ── Helper ─────────────────────────────────────────────────────────────────

def _save(sdf, name: str):
    """Save Spark DataFrame as single CSV in spark_output/."""
    out = str(OUTPUT_DIR / name)
    (sdf.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(out))
    log.info(f"  Saved: spark_output/{name}/")


# ── Entrypoint ─────────────────────────────────────────────────────────────

def run_full_pipeline():
    """Run all Spark tasks sequentially."""
    if not SPARK_AVAILABLE:
        log.error("PySpark not installed. Run: pip install pyspark")
        return False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    spark = get_spark()
    log.info(f"Spark version: {spark.version}")

    try:
        task_hunger_aggregation(spark)
        task_price_analysis(spark)
        task_nutrition_profiling(spark)
        task_risk_scoring(spark)
        task_production_analysis(spark)
        log.info("✅ Full Spark pipeline completed.")
    finally:
        spark.stop()
    return True


if __name__ == "__main__":
    from src.utils import ensure_data_exists
    if not ensure_data_exists():
        print("Data not found. Run: python data/generate_data.py")
        sys.exit(1)
    success = run_full_pipeline()
    sys.exit(0 if success else 1)
