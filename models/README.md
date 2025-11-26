# Models

This folder is used for **local model artifacts** produced by the training script and then
registered to Azure Machine Learning. In the GitHub repository, we usually **do not**
commit large binary models — instead, we:

1. Train the model locally (or in Azure ML) using `src/training/train_kmeans.py`.
2. Save the trained model bundle to `models/customer_kmeans.joblib`.
3. Register that model in **Azure ML Model Registry**.
4. Use the registered model from the **Batch Endpoint** for scoring.

## What gets saved here locally?

The main artifact is:

- `customer_kmeans.joblib`  
  A `joblib` bundle containing:
  - the fitted `KMeans` model
  - the fitted `StandardScaler`
  - the list of numeric feature column names (`numeric_cols`)

Example Python structure inside the bundle:

```python
{
    "model": kmeans,          # sklearn.cluster.KMeans
    "scaler": scaler,         # sklearn.preprocessing.StandardScaler
    "numeric_cols": [
        "recency_days",
        "frequency",
        "monetary",
        "avg_basket_size",
        "num_products",
    ],
}
```

This exact structure is expected by the Azure batch scoring script
`deployment/code/batch_driver.py`.

## How the model is produced

1. **Prepare data**  
   - Clean raw transactions and write to `data/processed/online_retail_2009_2011_clean.csv`
   - Build customer-level features and write to `data/features/customers_features.csv`

2. **Train K-Means**  
   Run:

   ```bash
   python src/training/train_kmeans.py
   ```

   This script:
   - loads the processed / feature data
   - scales the numeric columns
   - fits the KMeans model with `k=6`
   - computes basic metrics (e.g. silhouette score)
   - saves `customer_kmeans.joblib` into this `models/` folder

3. **Register in Azure ML (recommended)**  
   In the Azure ML Studio UI or via CLI/SDK:
   - Register `customer_kmeans.joblib` as a new Model version, e.g. `customer_kmeans:1`
   - Use that registered model in the **Batch Endpoint** deployment.
