import pandas as pd
import numpy as np

def add_rolling_stats(df: pd.DataFrame, sensor_cols, windows=(5, 20)):
    # Per-engine rolling stats
    out = df.copy()
    out = out.sort_values(["engine_id", "cycle"])
    for w in windows:
        grp = out.groupby("engine_id", group_keys=False)
        for c in sensor_cols:
            out[f"{c}_mean_w{w}"] = grp[c].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            out[f"{c}_std_w{w}"]  = grp[c].rolling(w, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
            out[f"{c}_min_w{w}"]  = grp[c].rolling(w, min_periods=1).min().reset_index(level=0, drop=True)
            out[f"{c}_max_w{w}"]  = grp[c].rolling(w, min_periods=1).max().reset_index(level=0, drop=True)
    return out

def make_training_table(df: pd.DataFrame, sensor_cols, windows=(5,20)):
    feats = add_rolling_stats(df, sensor_cols, windows=windows)
    # Keep only latest row per engine-cycle if we later want point-wise prediction,
    # but for training we can use all rows.
    return feats

def build_labels_rul_and_binary(df: pd.DataFrame, horizon: int = 30):
    # Binary label: failure within horizon cycles
    y_binary = (df["RUL"] <= horizon).astype(int)
    y_rul = df["RUL"].astype(float)
    return y_binary, y_rul

def feature_columns(df: pd.DataFrame):
    exclude = {"engine_id", "cycle", "RUL"}
    return [c for c in df.columns if c not in exclude]
