import os
import glob
from typing import List

import joblib
import pandas as pd

def _load_model_bundle():
    """Locate and load the joblib bundle inside AZUREML_MODEL_DIR."""
    model_dir = os.environ["AZUREML_MODEL_DIR"]  # set by Azure ML at runtime
    # Find the .joblib file recursively (handles versioned subfolders)
    candidates = glob.glob(os.path.join(model_dir, "**", "customer_kmeans.joblib"), recursive=True)
    if not candidates:
        raise FileNotFoundError(f"customer_kmeans.joblib not found under {model_dir}")
    bundle_path = candidates[0]
    print(f"Loading model bundle from: {bundle_path}")
    return joblib.load(bundle_path)

def init():
    """
    Called once when the batch job starts.

    We load the model bundle and cache the objects in global variables so that
    run() can reuse them for every mini-batch.
    """
    global kmeans, scaler, numeric_cols

    bundle = _load_model_bundle()
    kmeans = bundle["model"]
    scaler = bundle["scaler"]
    numeric_cols = bundle["numeric_cols"]

    print("Model, scaler and feature list loaded.")
    print(f"Numeric feature columns: {numeric_cols}")

def run(mini_batch: List[str]) -> pd.DataFrame:
    """
    Called repeatedly by Azure ML.

    mini_batch: a list of file paths on the *local* compute node.
                Each path points to a CSV file that Azure has downloaded
                from your input (storage account).

    For each file we:
      - read the CSV
      - select numeric feature columns
      - scale them with the trained scaler
      - predict clusters with KMeans
      - return a DataFrame with all original columns + 'cluster'
    """

    print(f"Scoring mini-batch with {len(mini_batch)} files")

    all_results = []

    for file_path in mini_batch:
        print(f"Reading input file: {file_path}")
        df = pd.read_csv(file_path)

        # Defensive check: make sure columns exist
        missing = [c for c in numeric_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns {missing} in file {file_path}")

        X = df[numeric_cols].copy()
        X_scaled = scaler.transform(X)
        clusters = kmeans.predict(X_scaled)

        out_df = df.copy()
        out_df["cluster"] = clusters

        all_results.append(out_df)

    # Batch endpoints expect a pandas DataFrame or ndarray as output
    result_df = pd.concat(all_results, ignore_index=True)
    print(f"Returning result with shape {result_df.shape}")
    return result_df