# wildlife_dashboard.py
# Streamlit dashboard + integrated Spark job runner (subprocess preferred)
#
# Run:
#   python -m streamlit run wildlife_dashboard.py
#
# Notes:
#  - Prefers to run a separate `spark-submit` process (so Streamlit stays responsive).
#  - If spark-submit is not available, tries an in-process pyspark run.
#  - Writes parquet with coalesce(1) for convenience; if parquet write fails (common on Windows),
#    it falls back to writing a CSV which the dashboard will load.
#  - Streams logs to the Streamlit UI in near real-time.

import streamlit as st
import pandas as pd
import numpy as np
import os
import glob
import pydeck as pdk
from streamlit_autorefresh import st_autorefresh
import threading
import queue
import time
import subprocess
import shlex
import shutil
import logging
from pathlib import Path
import sys
import json

# ---------- Configuration ----------
st.set_page_config(page_title="Wildlife Poaching Dashboard", layout="wide")
BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
PRED_CSV = DATA_DIR / "predicted_poaching.csv"
RISK_DIR = DATA_DIR / "risk_predictions"
RISK_DIR.mkdir(exist_ok=True, parents=True)
POACH_CSV = BASE_DIR / "poaching_data.csv"  # fallback
SPARK_SCRIPT = BASE_DIR / "spark_job.py"  # user spark job file (if present)
# Name of the single-parquet file (for convenience)
SINGLE_PARQUET = RISK_DIR / "predictions.parquet"

# ---------- Utilities ----------
def risk_to_color(score: float):
    if pd.isna(score):
        return [128, 128, 128]
    if score >= 0.66:
        return [220, 20, 60]
    if score >= 0.33:
        return [255, 215, 0]
    return [34, 139, 34]

@st.cache_data(ttl=5)
def load_predictions():
    """Load model predictions: prefer CSV, then parquet dir, then fallback to POACH_CSV, then generate sample."""
    # 1) explicit output CSV
    if PRED_CSV.exists():
        try:
            df = pd.read_csv(PRED_CSV)
            st.info(f"Loaded predictions from {PRED_CSV}")
            return df
        except Exception as e:
            st.warning(f"Failed to read {PRED_CSV}: {e}")

    # 2) parquet(s) inside RISK_DIR
    if RISK_DIR.exists() and any(RISK_DIR.glob("*.parquet")):
        try:
            # load latest parquet file (could be a folder written by spark)
            parqs = list(RISK_DIR.glob("*.parquet"))
            latest = max(parqs, key=lambda p: p.stat().st_mtime)
            df = pd.read_parquet(latest)
            st.info(f"Loaded predictions from {latest}")
            return df
        except Exception as e:
            st.warning(f"Failed to read parquet files: {e}")

    # 3) fallback to provided CSV
    if POACH_CSV.exists():
        try:
            df = pd.read_csv(POACH_CSV)
            # synthesize risk_score if absent
            temp_col = "temperature" if "temperature" in df.columns else df.columns[0]
            density_col = "animal_density" if "animal_density" in df.columns else df.columns[min(1, len(df.columns)-1)]
            temp_norm = (df[temp_col] - df[temp_col].min()) / (df[temp_col].max() - df[temp_col].min() + 1e-9)
            dens_norm = (df[density_col] - df[density_col].min()) / (df[density_col].max() - df[density_col].min() + 1e-9)
            df["risk_score"] = 0.6 * temp_norm + 0.4 * dens_norm
            st.info(f"Loaded base data from {POACH_CSV} and synthesized risk_score")
            return df
        except Exception as e:
            st.warning(f"Failed to read fallback {POACH_CSV}: {e}")

    # 4) generate sample data
    n = 20
    lats = np.random.uniform(-1.6, -1.4, size=n)
    lons = np.random.uniform(36.65, 36.72, size=n)
    df = pd.DataFrame({
        "id": [f"S{i+1:03d}" for i in range(n)],
        "lat": lats,
        "lon": lons,
        "temperature": np.random.uniform(30, 40, size=n),
        "animal_density": np.random.uniform(5, 15, size=n)
    })
    temp_norm = (df["temperature"] - df["temperature"].min()) / (df["temperature"].max() - df["temperature"].min() + 1e-9)
    dens_norm = (df["animal_density"] - df["animal_density"].min()) / (df["animal_density"].max() - df["animal_density"].min() + 1e-9)
    df["risk_score"] = 0.6 * temp_norm + 0.4 * dens_norm
    st.info("No data files found — using generated sample data")
    return df

def simulate_live_update(df: pd.DataFrame, jitter=0.0005):
    df2 = df.copy()
    if "lat" in df2.columns and "lon" in df2.columns:
        df2["lat"] = df2["lat"] + np.random.normal(scale=jitter, size=len(df2))
        df2["lon"] = df2["lon"] + np.random.normal(scale=jitter, size=len(df2))
    if "risk_score" in df2.columns:
        df2["risk_score"] = (df2["risk_score"] + np.random.normal(scale=0.02, size=len(df2))).clip(0, 1)
    return df2

def ensure_winutils_on_windows():
    """If running on Windows and winutils.exe found in PATH or common locations, set HADOOP_HOME."""
    if os.name != "nt":
        return
    # common places
    candidates = [
        Path(os.environ.get("HADOOP_HOME", "")) / "bin" / "winutils.exe",
        Path.home() / "Downloads" / "winutils.exe",
        Path("C:/hadoop/bin/winutils.exe"),
        Path.cwd() / "winutils.exe",
    ]
    for c in candidates:
        if c.exists():
            os.environ["HADOOP_HOME"] = str(c.parent.parent) if "hadoop" in str(c.parent.parent).lower() else str(c.parent)
            os.environ["PATH"] = str(c.parent) + os.pathsep + os.environ.get("PATH", "")
            return

# ---------- Spark runner (subprocess prefer) ----------
def run_spark_submit_subprocess(script_path: str, out_parquet_dir: str, out_csv: str, extra_env=None):
    """
    Run spark-submit as subprocess and stream stdout/stderr.
    Returns (ok: bool, message: str, all_logs: str)
    """
    spark_submit = shutil.which("spark-submit")
    if spark_submit is None:
        return False, "spark-submit not found in PATH", ""

    # build command: pass args via env or CLI as needed
    cmd = f'{shlex.quote(spark_submit)} --master local[*] {shlex.quote(script_path)}'
    # Some scripts may accept args to control output; we try env fallback instead
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    # Provide output paths in env so spark_job.py can read them if designed to
    env["OUT_PARQUET_DIR"] = str(out_parquet_dir)
    env["OUT_CSV"] = str(out_csv)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=True, env=env, text=True)
    logs = []
    try:
        for line in proc.stdout:
            logs.append(line.rstrip("\n"))
    except Exception as e:
        logs.append(f"[runner] error reading stdout: {e}")
    proc.wait()
    ok = proc.returncode == 0
    final_msg = f"spark-submit finished with exit code {proc.returncode}"
    return ok, final_msg, "\n".join(logs)

def run_spark_inprocess(script_path: Path, out_parquet_dir: str, out_csv: str):
    """
    Attempt to execute spark job in-process using pyspark (if available).
    This will import pyspark and run a function in the provided spark_job.py.
    The user spark_job.py should define a `main(csv_path=None, out_parquet=None, out_csv=None)` function.
    If not found, we run a fallback integrated pipeline that reads poaching_data.csv and writes outputs.
    """
    logs = []
    try:
        # import pyspark lazily
        from pyspark.sql import SparkSession
        import pyspark.sql.functions as F
    except Exception as e:
        return False, f"pyspark is not importable in-process: {e}", "\n".join(logs)

    try:
        spark = SparkSession.builder.master("local[*]").appName("PoachingRiskJob").getOrCreate()
        logs.append("Created SparkSession")

        # If user's script defines functions, import it
        # We'll try to import the script as a module by path
        module = None
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("user_spark_job", str(script_path))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as e:
            logs.append(f"Could not import user script: {e}; will run built-in minimal pipeline.")

        csv_path = str(POACH_CSV) if POACH_CSV.exists() else None

        if module and hasattr(module, "main"):
            logs.append("Found main() in user script — calling it (will pass env vars if accepted).")
            try:
                # Try calling with common arg pattern
                # many user scripts accept (csv_path, out_parquet, out_csv)
                try:
                    module.main(csv_path, out_parquet_dir, out_csv)
                except TypeError:
                    # fallback: call with no args
                    module.main()
                logs.append("User script main() completed.")
                return True, "Spark in-process job completed (user main)", "\n".join(logs)
            except Exception as e:
                logs.append(f"user script raised exception: {e}")
                # continue to built-in pipeline fallback

        # Built-in minimal pipeline: read CSV -> compute risk -> attempt parquet coalesce(1) -> fallback to CSV
        if csv_path is None:
            logs.append("No CSV path available to run pipeline.")
            return False, "No input CSV available for built-in pipeline", "\n".join(logs)

        logs.append(f"Reading CSV: {csv_path}")
        df = spark.read.option("header", True).option("inferSchema", True).csv(csv_path)
        logs.append("CSV loaded into Spark DataFrame")

        # Normalize columns if needed
        cols = [c.lower() for c in df.columns]
        # mapping for common names
        rename_map = {}
        if "latitude" in cols and "lat" not in cols:
            rename_map[df.columns[cols.index("latitude")]] = "lat"
        if "longitude" in cols and "lon" not in cols:
            rename_map[df.columns[cols.index("longitude")]] = "lon"
        if rename_map:
            df = df.select([F.col(c).alias(rename_map.get(c, c)) if c in rename_map else F.col(c) for c in df.columns])
            logs.append(f"Normalized columns: {rename_map}")

        # Replace nulls and compute risk_score if missing
        if "risk_score" not in [c.lower() for c in df.columns]:
            # simple normalization based on temperature & animal_density if present
            # fallback to zeros if missing
            tcol = None
            dcol = None
            for c in df.columns:
                if c.lower() == "temperature":
                    tcol = c
                if c.lower() == "animal_density":
                    dcol = c
            if tcol and dcol:
                logs.append("Computing risk_score from temperature & animal_density")
                tmin = float(df.agg(F.min(F.col(tcol))).collect()[0][0])
                tmax = float(df.agg(F.max(F.col(tcol))).collect()[0][0])
                dmin = float(df.agg(F.min(F.col(dcol))).collect()[0][0])
                dmax = float(df.agg(F.max(F.col(dcol))).collect()[0][0])
                # avoid division by zero
                tspan = tmax - tmin if tmax != tmin else 1.0
                dspan = dmax - dmin if dmax != dmin else 1.0
                temp_norm = ((F.col(tcol) - tmin) / tspan)
                dens_norm = ((F.col(dcol) - dmin) / dspan)
                df = df.withColumn("risk_score", (0.6 * temp_norm) + (0.4 * dens_norm))
            else:
                logs.append("temperature/animal_density not present — adding risk_score default 0")
                df = df.withColumn("risk_score", F.lit(0.0))

        # Attempt parquet write with coalesce(1)
        try:
            logs.append(f"Attempting parquet write to {out_parquet_dir} (coalesce(1))")
            target = out_parquet_dir
            # ensure target parent exists
            Path(target).mkdir(parents=True, exist_ok=True)
            df.coalesce(1).write.mode("overwrite").parquet(target)
            logs.append("Parquet write succeeded")
            return True, "Parquet write succeeded (in-process)", "\n".join(logs)
        except Exception as e:
            logs.append(f"Parquet write failed: {e}; will fall back to CSV")
            # try CSV fallback
            try:
                csv_target = out_csv
                logs.append(f"Writing CSV fallback to {csv_target}")
                # convert to pandas (careful: small dataset)
                pdf = df.toPandas()
                pdf.to_csv(csv_target, index=False)
                logs.append("CSV fallback write succeeded")
                return True, "CSV fallback write succeeded (in-process)", "\n".join(logs)
            except Exception as e2:
                logs.append(f"CSV fallback also failed: {e2}")
                return False, f"Both parquet and CSV fallback failed: {e2}", "\n".join(logs)
    except Exception as e:
        logs.append(f"Unexpected in-process error: {e}")
        return False, f"In-process spark runner error: {e}", "\n".join(logs)

def run_pipeline_threaded(log_q, run_mode="auto"):
    """
    Orchestrator that tries subprocess spark-submit first (if present), else in-process.
    Puts textual log lines into log_q (a queue.Queue instance).
    When finished, push a final tuple ("DONE", ok:bool, message:str)
    """
    ensure_winutils_on_windows()
    script_path = str(SPARK_SCRIPT) if SPARK_SCRIPT.exists() else None
    out_parquet_dir = str(RISK_DIR)
    out_csv = str(PRED_CSV)

    log_q.put("[runner] starting pipeline")
    # First try subprocess spark-submit if available and script exists
    if script_path and shutil.which("spark-submit"):
        log_q.put("[runner] found spark-submit and user script -> starting spark-submit subprocess")
        ok, msg, logs = run_spark_submit_subprocess(script_path, out_parquet_dir, out_csv, extra_env=None)
        for l in logs.splitlines():
            log_q.put(l)
        log_q.put(f"[runner] spark-submit result: {msg}")
        log_q.put(("DONE", ok, msg))
        return

    # If spark-submit not available, try in-process run via pyspark
    if script_path:
        log_q.put("[runner] spark-submit not found -> attempting in-process run (pyspark).")
    else:
        log_q.put("[runner] no user spark script found -> running built-in minimal pipeline in-process.")
    ok, msg, logs = run_spark_inprocess(SPARK_SCRIPT if script_path else Path(), out_parquet_dir, out_csv)
    for l in logs.splitlines():
        log_q.put(l)
    log_q.put(f"[runner] in-process result: {msg}")
    log_q.put(("DONE", ok, msg))

# ---------- Streamlit UI ----------
st.title("🦏 Wildlife Poaching Prediction — Dashboard (Spark integrated)")
st.markdown("This dashboard can run the Spark pipeline and display its outputs. Spark UI (if available) usually runs at http://localhost:4040")

col1, col2 = st.columns((2, 1))
with col2:
    st.header("Controls & Spark Runner")
    st.write(f"Pred CSV: `{PRED_CSV}`")
    st.write(f"Parquet dir: `{RISK_DIR}`")
    st.write(f"User spark script (if present): `{SPARK_SCRIPT}`")
    st.write("Spark UI: usually http://localhost:4040 (if running in-process)")

    run_button = st.button("Run Spark pipeline now")
    simulate = st.checkbox("Simulate live feed", value=True)
    refresh_interval = st.slider("Auto-refresh interval (seconds)", 2, 30, 5)
    n_top = st.number_input("Show top N high-risk points", 1, 500, 10)
    size_mode = st.selectbox("Dot size mode", ("Scale by risk (recommended)", "Fixed large", "Hybrid (pixels)"))
    scale_multiplier = st.slider("Size multiplier (when scaling)", 50, 400, 200)
    base_radius = st.slider("Base radius (meters)", 5, 100, 30)

# Log area
log_box = st.empty()
status_box = st.empty()

# If run_button pressed, start runner thread (non-blocking) and stream logs
if run_button:
    log_q = queue.Queue()
    thread = threading.Thread(target=run_pipeline_threaded, args=(log_q,), daemon=True)
    thread.start()

    logs = []
    status_box.info("Pipeline started — streaming logs below.")
    # Poll queue until DONE
    while True:
        try:
            item = log_q.get(timeout=0.25)
            if isinstance(item, tuple) and item and item[0] == "DONE":
                _, ok, message = item
                if ok:
                    status_box.success(f"Pipeline finished: {message}")
                    logs.append(f"[DONE] {message}")
                    log_box.code("\n".join(logs))
                    # Clear cached data and reload
                    try:
                        st.cache_data.clear()
                    except Exception:
                        pass
                    # Continue — do NOT automatically rerun to avoid confusing loops
                else:
                    status_box.error(f"Pipeline finished with error: {message}")
                    logs.append(f"[DONE-ERR] {message}")
                    log_box.code("\n".join(logs))
                break
            else:
                logs.append(str(item))
                # keep last ~5000 chars to avoid huge memory usage
                combined = "\n".join(logs[-2000:])
                log_box.code(combined)
        except queue.Empty:
            # keep UI responsive
            time.sleep(0.05)
            # show small spinner
            with st.spinner("Spark pipeline running..."):
                time.sleep(0.01)

# Load initial data (or regenerated)
base_df = load_predictions()

# Normalize column names (latitude/longitude -> lat/lon)
if "lat" not in base_df.columns and "latitude" in base_df.columns:
    base_df = base_df.rename(columns={"latitude": "lat", "longitude": "lon"})
# ensure id column
if "id" not in base_df.columns:
    base_df["id"] = [f"pt_{i+1}" for i in range(len(base_df))]

# map space
map_slot = col1.empty()

# Model summary
with col2:
    st.header("Model Summary")
    if "risk_score" in base_df.columns:
        avg_risk = base_df["risk_score"].mean()
        max_risk = base_df["risk_score"].max()
        st.metric("Average risk score", f"{avg_risk:.2f}")
        st.metric("Max risk score", f"{max_risk:.2f}")
    else:
        st.write("No risk_score column available in loaded data")

# Auto refresh support
if simulate:
    st_autorefresh(interval=refresh_interval * 1000, key="autorefresh")

if "live_df" not in st.session_state:
    st.session_state.live_df = base_df.copy()

if simulate:
    st.session_state.live_df = simulate_live_update(st.session_state.live_df)

live_df = st.session_state.live_df

# Map
if not ("lat" in live_df.columns and "lon" in live_df.columns):
    st.error("Loaded data does not contain latitude/longitude columns.")
else:
    plot_df = live_df.dropna(subset=["lat", "lon"]).copy()
    if "risk_score" not in plot_df.columns:
        plot_df["risk_score"] = 0.0
    plot_df["color"] = plot_df["risk_score"].apply(risk_to_color)

    if size_mode == "Scale by risk (recommended)":
        plot_df["marker_size"] = (plot_df["risk_score"].fillna(0) * scale_multiplier) + base_radius
        radius_min_pixels = max(6, int(base_radius / 2))
        radius_max_pixels = 250
    elif size_mode == "Fixed large":
        plot_df["marker_size"] = base_radius + scale_multiplier // 2
        radius_min_pixels = 8
        radius_max_pixels = 300
    else:
        plot_df["marker_size"] = (plot_df["risk_score"].fillna(0) * 30) + base_radius
        radius_min_pixels = 10
        radius_max_pixels = 120

    plot_df["marker_size"] = plot_df["marker_size"].clip(lower=1, upper=5000)
    top_df = plot_df.sort_values("risk_score", ascending=False).head(int(n_top))

    st.subheader("Map — Predicted Risk Zones")
    midpoint = (plot_df["lat"].mean(), plot_df["lon"].mean())
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=plot_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="marker_size",
        pickable=True,
        auto_highlight=True,
        radius_min_pixels=radius_min_pixels,
        radius_max_pixels=radius_max_pixels,
    )
    view_state = pdk.ViewState(latitude=midpoint[0], longitude=midpoint[1], zoom=12)
    deck = pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"text": "ID: {id}\nRisk: {risk_score:.2f}"})
    map_slot.pydeck_chart(deck)

    st.markdown("---")
    st.subheader("Top High-Risk Locations")
    cols_to_show = [c for c in ["id", "lat", "lon", "risk_score", "temperature", "animal_density"] if c in top_df.columns]
    st.dataframe(top_df[cols_to_show].reset_index(drop=True))

# Live Feed
with col2:
    st.header("Live Data Feed")
    if st.button("Force update / refresh"):
        st.session_state.live_df = simulate_live_update(st.session_state.live_df)
        st.experimental_rerun()
    st.write("Latest feed (sample):")
    st.dataframe(live_df.sample(min(10, len(live_df))).reset_index(drop=True))

st.markdown("---")
st.caption(
    "This dashboard will attempt to run your Spark job (spark_job.py) with spark-submit if available, "
    "or fall back to an in-process pipeline. Output goes to `data/risk_predictions` (parquet) or `data/predicted_poaching.csv` (CSV fallback)."
)
