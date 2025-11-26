"""
train_kmeans.py

Offline training script for customer segmentation on the Online Retail dataset.

Steps:
1. Load curated transactional data.
2. Clean & filter invalid rows.
3. Build customer-level features (RFM + a bit more).
4. Fit StandardScaler and KMeans (k = 6).
5. Save:
   - customer_features.csv      -> data/features/
   - customer_kmeans.joblib     -> models/
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_INPUT = PROJECT_ROOT / "data" / "processed" / "online_retail_2009_2011.csv"
FEATURES_OUT = PROJECT_ROOT / "data" / "features" / "customers_features.csv"
MODEL_OUT = PROJECT_ROOT / "models" / "customer_kmeans.joblib"

BEST_K = 6  # chosen from elbow + silhouette in the notebook

# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    print(f"Loading data from: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)
    print("Raw shape:", df.shape)
    print(df.head())
    return df

# ---------------------------------------------------------------------
# 2. Basic cleaning & total_price
# ---------------------------------------------------------------------

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove cancelled invoices (InvoiceNo starting with 'C')
    df = df[~df["invoice_no"].astype(str).str.startswith("C")]

    # Remove non-positive quantities and prices
    df = df[df["quantity"] > 0]
    df = df[df["unit_price"] > 0]

    # Ensure datetime
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    # Recompute total_price defensively
    df["total_price"] = df["quantity"] * df["unit_price"]

    print("Shape after cleaning:", df.shape)
    return df

# ---------------------------------------------------------------------
# 3. Build customer-level features
# ---------------------------------------------------------------------

def build_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates transactions into customer-level features:
    - recency_days
    - frequency
    - monetary
    - avg_basket_size
    - num_products
    - country
    """
    # Snapshot date = max invoice_date + 1 day
    snapshot_date = df["invoice_date"].max() + pd.Timedelta(days=1)
    print("Snapshot date:", snapshot_date)

    def mode_or_nan(x: pd.Series):
        m = x.mode()
        return m.iloc[0] if not m.empty else np.nan

    customer_features = (
        df.groupby("customer_id")
        .agg(
            recency_days=(
                "invoice_date",
                lambda x: (snapshot_date - x.max()).days,
            ),
            frequency=("invoice_no", "nunique"),
            monetary=("total_price", "sum"),
            avg_basket_size=("quantity", "mean"),
            num_products=("stock_code", "nunique"),
            country=("country", mode_or_nan),
        )
        .reset_index()
    )

    print("Customer-level features shape:", customer_features.shape)
    print(customer_features.head())
    print(customer_features.describe(include="all"))

    return customer_features

# ---------------------------------------------------------------------
# 4. Scale features & train KMeans
# ---------------------------------------------------------------------

def train_kmeans(customer_features: pd.DataFrame, k: int = BEST_K):
    numeric_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "avg_basket_size",
        "num_products",
    ]

    X = customer_features[numeric_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init="auto",
    )

    kmeans.fit(X_scaled)

    labels = kmeans.labels_
    sil = silhouette_score(X_scaled, labels)
    print(f"Trained KMeans with k={k}, silhouette_score={sil:.4f}")

    return kmeans, scaler, numeric_cols

# ---------------------------------------------------------------------
# 5. Save outputs
# ---------------------------------------------------------------------

def save_features(customer_features: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    customer_features.to_csv(path, index=False)
    print(f"Saved customer features (no clusters) to: {path}")


def save_model(
    model: KMeans,
    scaler: StandardScaler,
    numeric_cols: list[str],
    path: Path,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save everything needed for inference in one bundle
    bundle = {
        "model": model,
        "scaler": scaler,
        "numeric_cols": numeric_cols,
    }
    joblib.dump(bundle, path)
    print(f"Saved KMeans model bundle to: {path}")

# ---------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------

def main():
    # 1) Load & clean
    df = load_data(DATA_INPUT)
    df_clean = clean_transactions(df)

    # 2) Build customer features
    customer_features = build_customer_features(df_clean)

    # 3) Train KMeans
    kmeans, scaler, numeric_cols = train_kmeans(customer_features, k=BEST_K)

    # 4) Save features (without cluster labels)
    save_features(customer_features, FEATURES_OUT)

    # 5) Save model bundle
    save_model(kmeans, scaler, numeric_cols, MODEL_OUT)

    # 6) Also show basic cluster sizes (for sanity)
    X_scaled = scaler.transform(customer_features[numeric_cols])
    labels = kmeans.predict(X_scaled)
    cluster_sizes = pd.Series(labels).value_counts().sort_index()
    print("\nCluster sizes:")
    print(cluster_sizes)


if __name__ == "__main__":
    main()