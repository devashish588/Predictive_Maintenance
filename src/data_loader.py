import os
import pandas as pd

COLS = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]

def _read_cmaps_file(path: str) -> pd.DataFrame:
    # CMAPSS files are space-separated with a trailing empty column
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # Remove extra trailing column if present
    if df.shape[1] == 27:  # 26 + 1 empty
        df = df.iloc[:, :-1]
    df.columns = COLS
    return df

def load_fd001(raw_dir="data/raw"):
    train_path = os.path.join(raw_dir, "train_FD001.txt")
    test_path  = os.path.join(raw_dir, "test_FD001.txt")
    rul_path   = os.path.join(raw_dir, "RUL_FD001.txt")

    train = _read_cmaps_file(train_path)
    test  = _read_cmaps_file(test_path)
    rul   = pd.read_csv(rul_path, header=None, names=["RUL"])

    # Compute RUL for train
    train_max = train.groupby("engine_id")["cycle"].max().reset_index()
    train = train.merge(train_max, on="engine_id", suffixes=("", "_max"))
    train["RUL"] = train["cycle_max"] - train["cycle"]
    train.drop(columns=["cycle_max"], inplace=True)

    # For test, last cycle RUL is provided per engine in RUL_FD001
    test_max = test.groupby("engine_id")["cycle"].max().reset_index()
    test = test.merge(test_max, on="engine_id", suffixes=("", "_max"))
    # Map provided RUL at last cycle to all cycles as (last_cycle - current_cycle + provided_RUL)
    test = test.sort_values(["engine_id", "cycle"])
    last_cycle_rul = dict(zip(test_max["engine_id"], rul["RUL"]))
    test["RUL_last"] = test["engine_id"].map(last_cycle_rul)
    test["RUL"] = (test["cycle_max"] - test["cycle"]) + test["RUL_last"]
    test.drop(columns=["cycle_max"], inplace=True)

    return train, test

def get_sensor_columns(df: pd.DataFrame):
    # Common practice: drop some constant/low-informative sensors later if needed.
    return [c for c in df.columns if c.startswith("s")]
