"""
data_utils.py – Data loading, fake data generation, and preprocessing.

Responsibilities
----------------
- generate_fake_data()         : synthesise a DataFrame with realistic LTE KPIs
- load_csv_data()              : load real LTE CSV files from a folder
- preprocess()                 : clean, engineer features, scale → numpy array
- save_scaler() / load_scaler(): persist the fitted MinMaxScaler
"""

import os
import glob
import warnings
import pickle
import joblib  


import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config

warnings.filterwarnings("ignore")


# ─── Fake data ────────────────────────────────────────────────────────────────

def generate_fake_data(n_rows: int = 3000, anomaly_fraction: float = 0.03) -> pd.DataFrame:
    """
    Generate a synthetic LTE KPI DataFrame that mirrors the real dataset schema.
    A small fraction of rows are deliberately set to extreme values to serve as
    labelled anomalies for quick testing.

    Parameters
    ----------
    n_rows : int
        Number of rows to generate (default 3 000).
    anomaly_fraction : float
        Fraction of rows that will contain injected anomalies.

    Returns
    -------
    pd.DataFrame with columns matching the real LTE CSVs.
    """
    rng = np.random.default_rng(42)
    n_anomalies = max(1, int(n_rows * anomaly_fraction))

    # --- timestamps (1-second resolution) ---
    start = pd.Timestamp("2018-01-01 08:00:00")
    timestamps = [start + pd.Timedelta(seconds=i) for i in range(n_rows)]
    timestamps_str = [t.strftime("%Y.%m.%d_%H.%M.%S") for t in timestamps]

    # --- realistic KPI ranges (approximate from notebook outputs) ---
    rsrp   = rng.integers(-110, -60, n_rows).astype(float)
    rsrq   = rng.integers(-20,  -5,  n_rows).astype(float)
    snr    = rng.integers(-10,  30,  n_rows).astype(float)
    cqi    = rng.integers(1,    15,  n_rows).astype(float)
    rssi   = rsrp - rng.integers(5, 20, n_rows).astype(float)            # derived
    dl_br  = rng.integers(1000, 80000, n_rows).astype(float)
    ul_br  = rng.integers(50,   2000,  n_rows).astype(float)
    nrsrp  = rsrp - rng.integers(1, 10, n_rows).astype(float)            # neighbour slightly worse
    nrsrq  = rsrq - rng.integers(0,  3, n_rows).astype(float)
    dist   = rng.uniform(200, 5000, n_rows)

    # --- inject anomalies (very bad signal, zero throughput) ---
    anom_idx = rng.choice(n_rows, n_anomalies, replace=False)
    rsrp[anom_idx]  = rng.integers(-140, -120, n_anomalies)
    rsrq[anom_idx]  = rng.integers(-25,  -20,  n_anomalies)
    snr[anom_idx]   = rng.integers(-15,  -10,  n_anomalies)
    cqi[anom_idx]   = rng.integers(1,     3,   n_anomalies)
    dl_br[anom_idx] = rng.integers(0,    500,  n_anomalies)
    ul_br[anom_idx] = rng.integers(0,     50,  n_anomalies)

    # --- introduce some NaN-like '-' markers (mimic raw dataset) ---
    # We will keep them as proper NaN already here, preprocess() handles them.
    for arr in [snr, cqi, rssi, nrsrp, nrsrq, dist]:
        mask = rng.choice([True, False], n_rows, p=[0.05, 0.95])
        arr[mask] = np.nan

    operators = rng.choice(["A", "B"], n_rows)
    cell_ids  = rng.choice([1, 2, 3, 4], n_rows)

    df = pd.DataFrame(
        {
            "Timestamp":             timestamps_str,
            "Longitude":             rng.uniform(-9.0, -6.0, n_rows),
            "Latitude":              rng.uniform(51.0, 53.0, n_rows),
            "Speed":                 rng.integers(0, 120, n_rows),
            "Operatorname":          operators,
            "CellID":                cell_ids,
            "NetworkMode":           "LTE",
            "RSRP":                  rsrp,
            "RSRQ":                  rsrq,
            "SNR":                   snr,
            "CQI":                   cqi,
            "RSSI":                  rssi,
            "DL_bitrate":            dl_br,
            "UL_bitrate":            ul_br,
            "State":                 "D",
            "NRxRSRP":               nrsrp,
            "NRxRSRQ":               nrsrq,
            "ServingCell_Lon":       rng.uniform(-9.0, -6.0, n_rows),
            "ServingCell_Lat":       rng.uniform(51.0, 53.0, n_rows),
            "ServingCell_Distance":  dist,
            "operator":              operators,
            "source_file":           "fake_data.csv",
            "mobility_type":         "car",
        }
    )

    # store ground-truth anomaly labels as a helper column (dropped by preprocess)
    df["is_anomaly"] = False
    df.loc[anom_idx, "is_anomaly"] = True

    return df



def save_fake_csv(output_path: str = "fake_lte_data.csv", n_rows: int = 3000, anomaly_fraction: float = 0.03) -> None:
    """
    Generate a synthetic LTE dataset with injected anomalies and save it as CSV.
    """
    df_fake = generate_fake_data(n_rows=n_rows, anomaly_fraction=anomaly_fraction)
    df_fake.to_csv(output_path, index=False)
    print(f"Fake CSV saved to: {output_path}")
    print(f"Rows: {len(df_fake)}, Anomaly fraction: {anomaly_fraction}")


def generate_extreme_data() -> pd.DataFrame:
    """
    Generate a DataFrame with 500 normal rows followed by 64 rows of extreme anomaly.
    """
    # Generate normal baseline
    df_normal = generate_fake_data(n_rows=500, anomaly_fraction=0.0)
    
    # Create an extreme anomaly window (64 rows)
    extreme_rows = []
    for i in range(64):
        row = df_normal.iloc[-1].copy()  # take last normal row as template
        # Inject extreme values
        row['RSRP'] = -140
        row['RSRQ'] = -30
        row['SNR'] = -20
        row['CQI'] = 1
        row['DL_bitrate'] = 0
        row['UL_bitrate'] = 0
        row['NRxRSRP'] = -120
        row['NRxRSRQ'] = -25
        row['ServingCell_Distance'] = 10000
        extreme_rows.append(row)
    
    df_extreme = pd.DataFrame(extreme_rows)
    df_combined = pd.concat([df_normal, df_extreme], ignore_index=True)
    return df_combined

def generate_extreme_anomaly_csv(output_path="extreme_anomaly.csv"):
    """
    Generate a CSV with 500 normal rows followed by 64 rows of extreme anomaly.
    """
    df_combined = generate_extreme_data()
    df_combined.to_csv(output_path, index=False)
    print(f"Extreme anomaly CSV saved to {output_path}")

# ─── Real CSV loading ─────────────────────────────────────────────────────────

def load_csv_data(folder_path: str) -> pd.DataFrame:
    """
    Load all CSV files from *folder_path* (the LTE dataset car/static folder).
    Files are expected to follow the naming convention:
        ``A_YYYY.MM.DD_HH.MM.SS.csv``
    """
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {folder_path!r}")

    dfs = []
    for filepath in sorted(csv_files):
        filename = os.path.basename(filepath)
        operator = filename[0]          # 'A' or 'B'
        try:
            tmp = pd.read_csv(filepath)
            tmp["operator"]      = operator
            tmp["source_file"]   = filename
            tmp["mobility_type"] = "car"
            dfs.append(tmp)
        except Exception as exc:
            print(f"  Warning: could not load {filename}: {exc}")

    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(csv_files)} CSV files → {len(df):,} rows, {len(df.columns)} columns")
    return df


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    scaler: MinMaxScaler | None = None,
    fit_scaler: bool = True,
) -> tuple[np.ndarray, MinMaxScaler, list[str]]:
    """
    Full preprocessing pipeline that mirrors the notebook exactly.

    Steps
    -----
    1. Parse timestamps and sort by (operator, CellID, Timestamp).
    2. Replace '-' / '' placeholders with NaN; cast KPI columns to float.
    3. Drop rows where >50 % of KPIs are missing.
    4. Fill remaining NaN with column median.
    5. Engineer three additional features:
       - RSRP_delta     : rate of RSRP change per operator/cell
       - HO_pressure    : NRxRSRP − RSRP  (neighbour minus serving cell)
       - DL_efficiency  : DL_bitrate / (|RSRP| + epsilon)
    6. Min-Max scale all features to [0, 1].

    Parameters
    ----------
    df         : raw DataFrame (from generate_fake_data or load_csv_data).
    scaler     : pre-fitted MinMaxScaler (for inference) or None.
    fit_scaler : if True, fit a new scaler; if False, use the provided one.

    Returns
    -------
    (data_array, scaler, feature_names)
    """
    df = df.copy()

    # Which KPI columns actually exist?
    kpi_cols = [c for c in config.KPI_COLUMNS if c in df.columns]

    # 1. Parse timestamps & sort
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce"
        )
        df = df.dropna(subset=["Timestamp"])
        df = df.sort_values(["operator", "CellID", "Timestamp"]).reset_index(drop=True)

    # 2. Clean: '-' or '' → NaN, then cast to float
    for col in kpi_cols:
        if df[col].dtype == object:
            df[col] = df[col].replace({"-": np.nan, "": np.nan})
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Drop rows with >50 % missing KPIs
    threshold = int(len(kpi_cols) * 0.5)
    df = df.dropna(subset=kpi_cols, thresh=threshold)

    # 4. Fill NaN with column median
    for col in kpi_cols:
        df[col] = df[col].fillna(df[col].median())

    # 5. Feature engineering
    df["RSRP_delta"] = (
        df.groupby(["operator", "CellID"])["RSRP"].diff().fillna(0)
    )
    if "NRxRSRP" in df.columns:
        df["HO_pressure"] = (df["NRxRSRP"] - df["RSRP"]).fillna(0)
    else:
        df["HO_pressure"] = 0.0

    if "DL_bitrate" in df.columns:
        df["DL_efficiency"] = np.log1p(df["DL_bitrate"] / (df["RSRP"].abs() + 1e-6))
    else:
        df["DL_efficiency"] = 0.0

    eng_feats   = [c for c in config.ENGINEERED_FEATURES if c in df.columns]
    all_feats   = kpi_cols + eng_feats
    feature_arr = df[all_feats].values.astype(np.float32)

    # 6. Scale
    if fit_scaler:
        scaler = MinMaxScaler()
        feature_arr = scaler.fit_transform(feature_arr)
    else:
        assert scaler is not None, "Must provide a fitted scaler when fit_scaler=False"
        feature_arr = scaler.transform(feature_arr)

    print(f"Preprocessed shape: {feature_arr.shape}  features: {all_feats}")
    return feature_arr, scaler, all_feats


# ─── Scaler I/O ───────────────────────────────────────────────────────────────

# def save_scaler(scaler: MinMaxScaler, path: str = config.SCALER_PATH) -> None:
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     with open(path, "wb") as f:
#         pickle.dump(scaler, f)
#     print(f"Scaler saved → {path}")


# def load_scaler(path: str = config.SCALER_PATH) -> MinMaxScaler:
#     with open(path, "rb") as f:
#         scaler = pickle.load(f)
#     return scaler


def save_scaler(scaler: MinMaxScaler, path: str = config.SCALER_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)
    print(f"Scaler saved → {path}")

def load_scaler(path: str = config.SCALER_PATH):
    """
    Load the scaler from disk.
    Returns the scaler if successful, otherwise returns None.
    """
    # Try joblib first (official scikit-learn persistence)
    try:
        scaler = joblib.load(path)
        print("Scaler loaded successfully with joblib.")
        return scaler
    except Exception as e:
        print(f"Joblib load failed: {e}")

    # Fallback to pickle with encoding fix
    try:
        with open(path, "rb") as f:
            scaler = pickle.load(f)
        print("Scaler loaded with pickle.")
        return scaler
    except Exception as e:
        print(f"Warning: Could not load scaler from {path} – {e}")
        return None