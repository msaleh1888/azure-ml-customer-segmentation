# Azure Customer Segmentation Pipeline (K-Means + Azure ML Batch Endpoint)

## Overview

This project showcases a **production-grade, cloud-native Machine Learning pipeline** built on **Microsoft Azure**, designed to perform **customer segmentation** using **K-Means clustering**.  
It demonstrates real-world **MLOps**, **data engineering**, and **model deployment** skills.

The project is intentionally structured and documented to help you quickly understand:
- how I design end-to-end ML systems,
- how I work with Azure ML, Data Factory, and Blob Storage,
- how I structure professional codebases,
- and how I deploy scalable inference pipelines (Batch Endpoints).

**Author:** Mahmoud Saleh  
**Role:** Cloud ML Engineer / AI Engineer / Data Engineer

---

## Business Case

Online retailers often lack visibility into *who* their customers really are.  
By using clustering (K-Means) on behavioral features, a company can:

- Identify high-value loyal customers  
- Detect low-engagement customers at churn risk  
- Tailor marketing campaigns  
- Improve personalization & retention  
- Allocate marketing budget more efficiently

This project solves that problem by building an **automated customer segmentation engine**.

---

## High-Level Architecture (Azure)

![Architecture](azure/docs/architecture/azure_customer_segmentation_architecture.png)

The architecture follows Azure-recommended MLOps patterns:

### **Data Layer**
- Azure Blob Storage (Raw → Curated → Features → Predictions)
- Azure Data Factory pipeline (`pl_customer_clustering`) moves data between zones

### **ML Layer**
- Azure ML Workspace
- Azure ML Compute Cluster (DS3_v2)
- Model training job (`aml_job_cluster_customers.yml`)
- Model Registry (`customer_kmeans:1`)
- Batch Endpoint for scalable inference

### **Deployment Layer**
- Scoring code (`deployment/code/batch_driver.py`)
- Conda environment (`deployment/environment/conda.yml`)
- Mini-batch inference with autoscaling compute

---

## 📂 Project Structure

```text
azure-customer-segmentation/
│
├─ README.md
├─ .gitignore
│
├─ data/
│  ├─ raw/
│  ├─ processed/
│  ├─ features/
│  └─ predictions/
│
├─ src/
│  └─ training/
│     ├─ train_kmeans.py
│     └─ __init__.py
│
├─ deployment/
│  ├─ code/
│  │  └─ batch_driver.py
│  ├─ data/
│  │  └─ customers_features_file.yml
│  ├─ datastores/
│  │  └─ customer_features_store.yml
│  ├─ environment/
│  │  ├─ conda.yml
│  │  └─ customer_kmeans_environment_built.yml
│  ├─ endpoints/
│  │  ├─ customer_kmeans_batch_deployment.yml
│  │  └─ customer_kmeans_batch_endpoint.yml
│  └─ jobs/
│     └─ aml_job_cluster_customers.yml
│
├─ azure/
│  ├─ data-factory/
│  │  └─ pl_customer_clustering.json
│  └─ docs/
│     ├─ customer_segmentation_on_azure_ml_case_study.pdf
│     └─ architecture/
│        └─ azure_customer_segmentation_architecture.png
│
└─ models/
   └─ README.md
```

> **Note:** real data and model artifacts (full CSVs, `.joblib` files) are not committed to Git – they are stored in Azure Blob Storage and Azure ML Model Registry. The `data/` and `models/` folders are mainly for local experimentation and small samples.

---

# Infrastructure-as-Code (Azure YAML Files)

This project includes a set of exported Azure Machine Learning YAML files under:

```
deployment/endpoints/
```

These files capture the **actual configuration** of the Azure ML Batch Endpoint, deployment, model, environment, and associated data assets. They allow the entire cloud deployment to be **reproduced programmatically** without relying on the Azure UI.

## Included YAMLs

| File | Purpose |
|------|---------|
| `deployment/endpoints/customer_kmeans_batch_endpoint.yml` | Full definition of the Batch Endpoint (name, scoring configuration, I/O, compute bindings) |
| `deployment/endpoints/customer_kmeans_batch_deployment.yml` | Deployment configuration (model version, environment, mini-batch size, parallelism settings) |
| `deployment/environment/customer_kmeans_environment_built.yml` | Immutable Azure ML environment (Docker base image + Conda dependencies) |
| `azure/aml/datastores/mlpipelinefeatures.yml` | Datastore definition pointing to the Blob Storage `features/` container |
| `azure/aml/data/customers_features_file.yml` | Dataset definition for the feature CSV used by the batch job |

## Why these files matter

These YAMLs demonstrate:

- **Reproducible cloud ML infrastructure**
- **Version-controlled deployments**
- Ability to work with **Azure ML CLI** and **ARM-based resources**
- Real-world experience with **Batch Endpoints**, **Model Registry**, **Environment management**, and **Datastores**

They allow another engineer to fully recreate the Azure ML setup using:

```bash
az ml batch-endpoint create -f customer_kmeans_batch_endpoint.yml
az ml batch-deployment create -f customer_kmeans_batch_deployment.yml
```

---

## Key Features

### **Feature Engineering**

Generated per customer:

- `recency_days` – days since last purchase  
- `frequency` – number of distinct invoices  
- `monetary` – total revenue  
- `avg_basket_size` – average quantity per order  
- `num_products` – number of distinct products purchased  
- `country` – main customer country

###  **Model Training**

- Data cleaned and aggregated into customer-level features  
- Features standardized with **StandardScaler**  
- **Elbow Method** and **Silhouette Score** used to choose the number of clusters  
- Final model: `KMeans(n_clusters=6, random_state=42)`  
- Trained bundle (model + scaler + feature metadata) saved as `customer_kmeans.joblib`  

###  **Azure ML Deployment**

- Model registered in **Azure ML Model Registry**  
- Batch Endpoint created to support **file-based, large-scale inference**  
- `deployment/code/batch_driver.py`:
  - loads the registered model bundle from `AZUREML_MODEL_DIR`
  - reads CSV mini-batches from Blob Storage
  - scales numeric features
  - predicts clusters
  - returns a DataFrame with a new `cluster` column  

- Outputs written to Blob Storage under `/predictions/`.

###  **Data Factory Pipeline**

- `pl_customer_clustering` orchestrates movement between:
  - `raw/` → `curated/` → `features/`  
- This mirrors a typical **data lake zone** pattern and can be extended to trigger the batch endpoint on new data.

---

##  Running the Project Locally

### 1. Install dependencies

Create and activate a virtual environment (optional but recommended), then:

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Place the original dataset as:

```text
data/raw/online_retail_2009_2011.csv
```

(Or adjust `train_kmeans.py` paths if your file name differs.)

### 3. Train the model locally

```bash
python src/training/train_kmeans.py
```

This will:

- load the processed / feature data,
- build RFM-style features per customer,
- train the K-Means model with `k=6`,
- save `models/customer_kmeans.joblib`,
- optionally write `data/features/customers_features.csv`.

---

##  Running the Project on Azure

### 1. Submit the training job to Azure ML

From the project root, with Azure CLI configured and the correct subscription/workspace active:

```bash
az ml job create -f deployment/jobs/aml_job_cluster_customers.yml
```

This will:

- build an environment from `deployment/environment/conda.yml`,
- run `src/training/train_kmeans.py` on your Azure ML compute cluster,
- log metrics and artifacts in the workspace.

### 2. Register the trained model

From the Azure ML Studio UI or CLI:

- Register `customer_kmeans.joblib` as a Model, e.g. `customer_kmeans:1`.

### 3. Create the Batch Endpoint

In Azure ML Studio:

- Create a Batch Endpoint  
- Use:
  - Model: `customer_kmeans`  
  - Code: `deployment/code/batch_driver.py`  
  - Environment: `deployment/environment/conda.yml`  
  - Compute: your CPU cluster (e.g. `Standard_DS3_v2`)

### 4. Run a batch scoring job

- Input: dataset pointing to `features/customers_features.csv` in Blob Storage  
- Output: a folder under `/predictions/` in your Blob container  

Azure ML will manage:

- mini-batching  
- parallelization  
- retries  
- logging (stdout/stderr)  
- job lifecycle and artifacts  

---

## Results

The batch scoring job produces a file such as:

```text
data/predictions/predictions.csv
```

With columns like:

- `customer_id`  
- `recency_days`  
- `frequency`  
- `monetary`  
- `avg_basket_size`  
- `num_products`  
- `country`  
- `cluster` ← model output

These clusters can be used directly in:

- CRM systems  
- Marketing segmentation workflows  
- Power BI dashboards  
- Retention/churn analysis  

---

## Full Case Study Document

A complete case study describing the project, decisions, and Azure architecture is available at:

```text
azure/docs/customer_segmentation_on_azure_ml_case_study.pdf
```

It includes:

- Business context  
- Architecture diagram  
- Technical details  
- Cluster insights  
- Future improvements  

---

## Why This Project Matters

This repository reflects practical experience in building and operating **end-to-end machine learning systems** on Azure.  
It brings together several core capabilities:

- Designing scalable pipelines that integrate **data engineering**, **model training**, and **deployment**  
- Working effectively with Azure ML (workspace, compute clusters, environments, model registry, batch endpoints)  
- Managing data using **Azure Blob Storage** and **Azure Data Factory** within a clean data lake structure  
- Applying MLOps best practices to ensure reproducibility, modularity, and robustness  
- Communicating both the **technical architecture** and the **business impact** clearly  
- Organizing a production-style Python codebase with well-defined separation between training, deployment, and infrastructure configuration

I’m always open to discussing the system design, the Azure components, or potential extensions such as scheduled retraining, monitoring, or downstream integrations.

---

## Contact

**Mahmoud Saleh**  
Cloud ML Engineer / AI Developer  

- GitHub: *https://github.com/msaleh1888*  
- LinkedIn: *https://www.linkedin.com/in/mahmoud-saleh-ba57886a/*  
- Email: *mahmoud.saleh1888@gmail.com*  
