# Global Development Hierarchical Cluster Intelligence

Production-ready Streamlit application for country development segmentation using Hierarchical Clustering.

## Run Locally

```bash
cd "/Users/yashodip/Documents/New project/Global_Development_Hierarchical_Cluster_Intelligence"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Pages

- Home
- Prediction
- Analytics Dashboard
- Data Insights
- Model Performance
- About Project

## Model

- Algorithm: Hierarchical Clustering / AgglomerativeClustering
- Target: Country development segment
- Features: child mortality, exports, health spend, imports, income, inflation, life expectancy, fertility rate, GDP per capita

## Files

- `app.py`: Streamlit application
- `requirements.txt`: deployment dependencies
- `README.md`: project documentation
- `Hierarchical.ipynb`: provided notebook copied unchanged
- `hierarchical_clustering_model.pkl`: provided pickle copied and renamed by algorithm
- `dataset.csv`: country development dataset generated from the provided pickle state

## Asset Generation Code

```python
from pathlib import Path
import shutil
import warnings
import joblib

source_dir = Path("/Users/yashodip/Documents/ML MODELS")
project_dir = Path("/Users/yashodip/Documents/New project/Global_Development_Hierarchical_Cluster_Intelligence")
project_dir.mkdir(parents=True, exist_ok=True)

shutil.copy2(source_dir / "Hierarchical.ipynb", project_dir / "Hierarchical.ipynb")
shutil.copy2(source_dir / "Hierarchical_Project_file.pkl", project_dir / "hierarchical_clustering_model.pkl")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    state = joblib.load(source_dir / "Hierarchical_Project_file.pkl")

df = state["df_clustered"].copy()
feature_columns = ["child_mort", "exports", "health", "imports", "income", "inflation", "life_expec", "total_fer", "gdpp"]
profiles = df.groupby("Cluster")[feature_columns].mean()
score = (
    profiles["income"].rank()
    + profiles["gdpp"].rank()
    + profiles["life_expec"].rank()
    + profiles["health"].rank()
    - profiles["child_mort"].rank()
    - profiles["total_fer"].rank()
    - profiles["inflation"].rank()
)
ordered = list(score.sort_values().index)
labels = ["Priority Support", "Growth Transition", "Advanced Economy"]
summaries = {
    "Priority Support": "High intervention priority",
    "Growth Transition": "Moderate development momentum",
    "Advanced Economy": "Stable high-development profile",
}
cluster_map = {int(cluster_id): labels[index] for index, cluster_id in enumerate(ordered)}
df["cluster"] = df["Cluster"].astype(int)
df["cluster_name"] = df["cluster"].map(cluster_map)
df["segment_summary"] = df["cluster_name"].map(summaries)
df = df.drop(columns=["Cluster"])
df[["country"] + feature_columns + ["cluster", "cluster_name", "segment_summary"]].to_csv(project_dir / "dataset.csv", index=False)
```
