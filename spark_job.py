# spark_job.py  -- improved, developer-friendly
import os
import sys
import json
import time
import webbrowser
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

# ---------- Config ----------
CSV_INPUT = "poaching_data.csv"           # input CSV (place in working dir)
OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "predicted_poaching.csv"
SUMMARY_DIR = Path("risk_prediction")
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = SUMMARY_DIR / "summary.json"

APP_NAME = "PoachingRiskJob"

# ---------- Start Spark ----------
spark = (
    SparkSession.builder
    .appName(APP_NAME)
    .getOrCreate()
)
sc = spark.sparkContext

# Print UI URL (Spark exposes uiWebUrl on the SparkContext)
ui_url = getattr(sc, "uiWebUrl", None)
if ui_url:
    print(f"Spark UI should be available at: {ui_url}")
    try:
        # Try to open browser automatically (harmless if it fails)
        webbrowser.open(ui_url)
    except Exception:
        pass
else:
    print("Spark UI URL not found on SparkContext (older Spark?). Try http://localhost:4040,4041...")

print("Spark version:", spark.version)
print("Working directory:", os.getcwd())

def safe_read_csv(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}. Place your CSV in the working directory.")
    df = spark.read.option("header", True).option("inferSchema", True).csv(str(p))
    return df

def normalize_columns(df):
    # lowercase mapping -> preserve original casing while renaming
    col_map = {c.lower().strip(): c for c in df.columns}
    rename_map = {}
    if "latitude" in col_map and "longitude" in col_map:
        rename_map[col_map["latitude"]] = "lat"
        rename_map[col_map["longitude"]] = "lon"
    # normalize poaching_incident name if present (trim/case)
    for k, v in col_map.items():
        if k == "poaching_incident":
            rename_map[v] = "poaching_incident"
    if rename_map:
        df = df.select([col(c).alias(rename_map.get(c, c)) for c in df.columns])
    return df

def resolve_columns(df):
    lower_cols = {c.lower(): c for c in df.columns}
    # temperature and animal_density resolution with fallbacks
    temp_col = lower_cols.get("temperature", None)
    dens_col = lower_cols.get("animal_density", None)
    if temp_col is None:
        # pick first numeric-like column if possible
        temp_col = df.columns[0]
    if dens_col is None:
        dens_col = df.columns[min(1, len(df.columns)-1)]
    return temp_col, dens_col

def compute_risk(df):
    temp_col, dens_col = resolve_columns(df)

    # coerce missing numeric values to 0.0 safely
    df = df.withColumn(temp_col, when(col(temp_col).isNull(), 0.0).otherwise(col(temp_col))) \
           .withColumn(dens_col, when(col(dens_col).isNull(), 0.0).otherwise(col(dens_col)))

    # compute min/max safely (collect small metadata)
    tmin = df.agg({temp_col: "min"}).collect()[0][0] or 0.0
    tmax = df.agg({temp_col: "max"}).collect()[0][0] or 0.0
    dmin = df.agg({dens_col: "min"}).collect()[0][0] or 0.0
    dmax = df.agg({dens_col: "max"}).collect()[0][0] or 0.0

    tspan = (tmax - tmin) or 1.0
    dspan = (dmax - dmin) or 1.0

    df = df.withColumn("temp_norm", (col(temp_col) - float(tmin)) / float(tspan)) \
           .withColumn("dens_norm", (col(dens_col) - float(dmin)) / float(dspan)) \
           .withColumn("risk_score", (col("temp_norm") * 0.6) + (col("dens_norm") * 0.4))

    # simple label for high risk (tunable)
    df = df.withColumn("label", when(col("risk_score") >= 0.66, "HIGH")
                                  .when(col("risk_score") >= 0.33, "MEDIUM")
                                  .otherwise("LOW"))
    return df

def write_predictions(df):
    # Try parquet first; if it fails due to native lib issues, fallback to single CSV
    parquet_path = str(OUT_DIR / "risk_predictions_parquet")
    try:
        print("Attempting Parquet write to:", parquet_path)
        # repartition to avoid creating many files; small datasets -> 1 partition is ok
        df.repartition(1).write.mode("overwrite").parquet(parquet_path)
        print("Parquet write OK:", parquet_path)
    except Exception as e:
        print("Parquet write failed (likely native/Hadoop issue). Falling back to CSV. Error:", e)

    # Always produce a small driver CSV copy for Streamlit consumption
    try:
        pdf = df.toPandas()
        pdf.to_csv(OUT_CSV, index=False)
        print("Wrote driver CSV to:", OUT_CSV)
    except Exception as e:
        print("Failed writing driver CSV:", e)
        raise

def write_summary(df):
    # driver-side summary JSON with simple stats
    pdf = df.select("risk_score").toPandas()
    summary = {
        "rows": int(df.count()),
        "avg_risk": float(pdf["risk_score"].mean()) if not pdf["risk_score"].isnull().all() else None,
        "max_risk": float(pdf["risk_score"].max()) if not pdf["risk_score"].isnull().all() else None,
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("Wrote summary JSON to:", SUMMARY_JSON)

def main():
    # read
    try:
        df = safe_read_csv(CSV_INPUT)
    except FileNotFoundError as e:
        print(e)
        spark.stop()
        sys.exit(2)

    # normalize + compute
    df = normalize_columns(df)
    df = compute_risk(df)

    # Force action so job shows in UI
    print("Forcing Spark action: counting rows...")
    total = df.count()
    print("Total rows:", total)

    # Give you a short window to open the Spark UI and inspect the job/stage
    wait_seconds = 15
    print(f"Waiting {wait_seconds}s so you can open Spark UI and inspect jobs (or use the opened browser).")
    time.sleep(wait_seconds)

    # write predictions (this triggers another job)
    write_predictions(df)

    # write summary
    write_summary(df)

    # final pause: give you a chance to inspect after writes (press Enter to finish)
    try:
        print("Job finished. Press Enter in this console to stop Spark and exit (or wait 10s).")
        # wait up to 10s for user to press Enter; otherwise continue
        import select
        if sys.stdin and select.select([sys.stdin], [], [], 10)[0]:
            _ = sys.stdin.readline()
    except Exception:
        # fallback sleep if select not available
        time.sleep(3)

    spark.stop()
    print("Spark stopped. Goodbye.")

if __name__ == "__main__":
    main()


