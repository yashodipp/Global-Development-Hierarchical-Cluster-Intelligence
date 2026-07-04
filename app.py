from __future__ import annotations

import math
import warnings
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    auc,
    calinski_harabasz_score,
    davies_bouldin_score,
    roc_curve,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "hierarchical_clustering_model.pkl"

PROJECT_TITLE = "Global Development Hierarchical Cluster Intelligence"
PROJECT_SUBTITLE = (
    "Enterprise analytics for country development segmentation using hierarchical "
    "clustering, macroeconomic indicators, and decision intelligence."
)
ALGORITHM_NAME = "Hierarchical Clustering"
TARGET_NAME = "Country Development Segment"

FEATURE_COLUMNS = [
    "child_mort",
    "exports",
    "health",
    "imports",
    "income",
    "inflation",
    "life_expec",
    "total_fer",
    "gdpp",
]

FEATURE_CONFIG = {
    "child_mort": {
        "label": "Child Mortality",
        "unit": "deaths per 1,000 births",
        "help": "Deaths of children under 5 per 1,000 live births.",
    },
    "exports": {
        "label": "Exports",
        "unit": "% of GDP",
        "help": "Exports of goods and services as a percentage of GDP.",
    },
    "health": {
        "label": "Health Spend",
        "unit": "% of GDP",
        "help": "Total health spending as a percentage of GDP.",
    },
    "imports": {
        "label": "Imports",
        "unit": "% of GDP",
        "help": "Imports of goods and services as a percentage of GDP.",
    },
    "income": {
        "label": "Net Income",
        "unit": "USD per person",
        "help": "Net income per person.",
    },
    "inflation": {
        "label": "Inflation",
        "unit": "% annual",
        "help": "Annual inflation growth rate.",
    },
    "life_expec": {
        "label": "Life Expectancy",
        "unit": "years",
        "help": "Average life expectancy at birth.",
    },
    "total_fer": {
        "label": "Fertility Rate",
        "unit": "children per woman",
        "help": "Average number of children per woman.",
    },
    "gdpp": {
        "label": "GDP Per Capita",
        "unit": "USD",
        "help": "Gross domestic product per capita.",
    },
}

CLUSTER_COLORS = {
    "Priority Support": "#e5484d",
    "Growth Transition": "#f59e0b",
    "Advanced Economy": "#15a46e",
}


st.set_page_config(
    page_title=PROJECT_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-0: #f6f8fb;
            --bg-1: #eaf2fb;
            --surface: rgba(255, 255, 255, 0.80);
            --surface-strong: rgba(255, 255, 255, 0.94);
            --text: #102033;
            --muted: #64748b;
            --line: rgba(71, 85, 105, 0.16);
            --primary: #2563eb;
            --primary-2: #0891b2;
            --accent: #f59e0b;
            --success: #15a46e;
            --danger: #e5484d;
            --shadow: 0 24px 70px rgba(15, 23, 42, 0.11);
        }

        @media (prefers-color-scheme: dark) {
            :root {
                --bg-0: #07111f;
                --bg-1: #0d1727;
                --surface: rgba(18, 29, 48, 0.76);
                --surface-strong: rgba(21, 32, 52, 0.94);
                --text: #f5f8ff;
                --muted: #a8b4c6;
                --line: rgba(226, 232, 240, 0.14);
                --primary: #6ea8fe;
                --primary-2: #3dd6e7;
                --accent: #ffd166;
                --success: #52d69b;
                --danger: #ff6b6b;
                --shadow: 0 24px 70px rgba(0, 0, 0, 0.34);
            }
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 12%, rgba(37, 99, 235, 0.15), transparent 28%),
                radial-gradient(circle at 88% 8%, rgba(8, 145, 178, 0.13), transparent 25%),
                linear-gradient(135deg, var(--bg-0) 0%, var(--bg-1) 100%);
            color: var(--text);
        }

        .block-container {
            max-width: 1440px;
            padding-top: 1.15rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(12, 20, 36, 0.98), rgba(14, 45, 70, 0.96));
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] * {
            color: #eef6ff !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 42px;
            border-radius: 12px;
            padding: 0.35rem 0.45rem;
            transition: transform 160ms ease, background 160ms ease;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255, 255, 255, 0.10);
            transform: translateX(2px);
        }

        .sidebar-brand {
            padding: 0.75rem 0.2rem 1.15rem 0.2rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 0.75rem;
        }

        .sidebar-title {
            color: #ffffff;
            font-size: 1.03rem;
            font-weight: 900;
            line-height: 1.22;
        }

        .sidebar-subtitle {
            color: #b9d9f2;
            font-size: 0.78rem;
            margin-top: 0.35rem;
            line-height: 1.4;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: clamp(2.3rem, 4vw, 3.7rem);
            border-radius: 22px;
            background:
                linear-gradient(135deg, rgba(12, 42, 93, 0.96), rgba(18, 114, 144, 0.86)),
                url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='1320' height='520' viewBox='0 0 1320 520'%3E%3Cpath d='M75 398 C230 250 360 435 515 300 C685 148 812 282 976 130 C1062 50 1176 75 1278 142' stroke='rgba(255,255,255,0.22)' stroke-width='3' fill='none'/%3E%3Cpath d='M125 118 C245 180 342 78 470 145 C620 225 735 110 880 190 C1028 270 1125 188 1235 220' stroke='rgba(255,255,255,0.13)' stroke-width='2' fill='none'/%3E%3Ccircle cx='230' cy='250' r='5' fill='rgba(255,255,255,0.58)'/%3E%3Ccircle cx='516' cy='300' r='7' fill='rgba(255,255,255,0.68)'/%3E%3Ccircle cx='976' cy='130' r='6' fill='rgba(255,255,255,0.58)'/%3E%3C/svg%3E");
            background-size: cover;
            color: #ffffff;
            box-shadow: var(--shadow);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        .hero::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, rgba(2, 6, 23, 0.22), transparent 72%);
            pointer-events: none;
        }

        .hero-content {
            position: relative;
            z-index: 1;
            max-width: 1030px;
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            min-height: 30px;
            border-radius: 999px;
            padding: 0.36rem 0.72rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #d8f6ff;
            font-size: 0.78rem;
            font-weight: 850;
            text-transform: uppercase;
            letter-spacing: 0;
            margin-bottom: 0.8rem;
        }

        .hero-title {
            color: #ffffff;
            font-size: clamp(2.25rem, 4.55vw, 5.15rem);
            line-height: 1.02;
            font-weight: 950;
            letter-spacing: 0;
            margin: 0 0 1rem 0;
        }

        .hero-subtitle {
            color: rgba(255, 255, 255, 0.88);
            font-size: clamp(1.02rem, 1.55vw, 1.26rem);
            line-height: 1.58;
            max-width: 920px;
            margin: 0;
        }

        .section-title {
            color: var(--text);
            font-size: 1.42rem;
            font-weight: 900;
            letter-spacing: 0;
            margin: 1.22rem 0 0.62rem 0;
        }

        .section-copy {
            color: var(--muted);
            font-size: 0.98rem;
            line-height: 1.62;
            margin-bottom: 1rem;
        }

        .glass-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.08rem;
            box-shadow: 0 18px 55px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(18px);
            transition: transform 170ms ease, box-shadow 170ms ease, border-color 170ms ease;
            min-height: 100%;
        }

        .glass-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 22px 64px rgba(15, 23, 42, 0.13);
            border-color: rgba(37, 99, 235, 0.26);
        }

        .metric-card {
            border-left: 4px solid var(--primary);
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.80rem;
            font-weight: 800;
            letter-spacing: 0;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }

        .metric-value {
            color: var(--text);
            font-size: clamp(1.35rem, 2vw, 1.85rem);
            font-weight: 950;
            line-height: 1.12;
            overflow-wrap: anywhere;
        }

        .metric-caption {
            color: var(--muted);
            font-size: 0.86rem;
            line-height: 1.42;
            margin-top: 0.44rem;
        }

        .feature-title {
            color: var(--text);
            font-size: 1rem;
            font-weight: 850;
            margin-bottom: 0.38rem;
            line-height: 1.3;
        }

        .feature-copy {
            color: var(--muted);
            font-size: 0.91rem;
            line-height: 1.55;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            border-radius: 999px;
            padding: 0.42rem 0.78rem;
            font-weight: 850;
            font-size: 0.80rem;
            border: 1px solid transparent;
            white-space: normal;
        }

        .pill-green {
            color: #047857;
            background: rgba(21, 164, 110, 0.15);
            border-color: rgba(21, 164, 110, 0.26);
        }

        .pill-amber {
            color: #a16207;
            background: rgba(245, 158, 11, 0.16);
            border-color: rgba(245, 158, 11, 0.28);
        }

        .pill-red {
            color: #b91c1c;
            background: rgba(229, 72, 77, 0.14);
            border-color: rgba(229, 72, 77, 0.26);
        }

        .prediction-result {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.12), rgba(8, 145, 178, 0.11));
            border: 1px solid rgba(37, 99, 235, 0.22);
            border-radius: 8px;
            padding: 1.32rem;
        }

        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] button {
            width: 100%;
            border-radius: 8px;
            border: 1px solid rgba(37, 99, 235, 0.30);
            background: linear-gradient(135deg, var(--primary), var(--primary-2));
            color: #ffffff !important;
            font-weight: 850;
            padding: 0.72rem 1rem;
            box-shadow: 0 14px 34px rgba(37, 99, 235, 0.20);
            transition: transform 160ms ease, box-shadow 160ms ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 18px 45px rgba(37, 99, 235, 0.30);
        }

        div[data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.08);
        }

        div[data-testid="stDataFrame"] {
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid var(--line);
        }

        .small-note {
            color: var(--muted);
            font-size: 0.84rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required feature columns: {missing}")

    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if "country" not in data.columns:
        data.insert(0, "country", [f"Country {index + 1}" for index in range(len(data))])
    if "cluster" not in data.columns:
        if "Cluster" in data.columns:
            data["cluster"] = data["Cluster"]
        else:
            data["cluster"] = -1
    if "cluster_name" not in data.columns:
        data["cluster_name"] = data["cluster"].map(lambda value: f"Cluster {int(value)}")
    if "segment_summary" not in data.columns:
        data["segment_summary"] = data["cluster_name"].map(cluster_summary).fillna("Cluster profile")

    data["cluster"] = pd.to_numeric(data["cluster"], errors="coerce").fillna(-1).astype(int)
    return data.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_project_state() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = joblib.load(MODEL_PATH)

    if isinstance(state, dict):
        return state
    return {"agglomerative_model": state}


def cluster_summary(cluster_name: str) -> str:
    summaries = {
        "Priority Support": "High intervention priority",
        "Growth Transition": "Moderate development momentum",
        "Advanced Economy": "Stable high-development profile",
    }
    return summaries.get(str(cluster_name), "Cluster profile")


def ensure_scaler(state: dict[str, Any], data: pd.DataFrame) -> StandardScaler:
    scaler = state.get("standard_scaler")
    if scaler is not None and hasattr(scaler, "transform"):
        return scaler

    fallback_scaler = StandardScaler()
    fallback_scaler.fit(data[FEATURE_COLUMNS])
    return fallback_scaler


def get_runtime_objects() -> tuple[pd.DataFrame, Any, StandardScaler, pd.DataFrame]:
    data = load_dataset().copy()
    state = load_project_state()
    model = state.get("agglomerative_model") or state.get("model")
    scaler = ensure_scaler(state, data)

    if model is None:
        raise ValueError("No hierarchical clustering model was found in the project pickle.")

    expected_features = int(getattr(scaler, "n_features_in_", len(FEATURE_COLUMNS)))
    if expected_features != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Scaler expects {expected_features} features, but this app is configured "
            f"with {len(FEATURE_COLUMNS)}."
        )

    scaled = scaler.transform(data[FEATURE_COLUMNS])
    labels = extract_training_labels(model, data)
    data["cluster"] = labels.astype(int)
    data = apply_cluster_names(data)
    centroids = compute_scaled_centroids(scaled, labels)
    return data, model, scaler, centroids


def extract_training_labels(model: Any, data: pd.DataFrame) -> np.ndarray:
    labels = getattr(model, "labels_", None)
    if labels is not None and len(labels) == len(data):
        return np.asarray(labels).astype(int)
    return data["cluster"].to_numpy(dtype=int)


def apply_cluster_names(data: pd.DataFrame) -> pd.DataFrame:
    if "cluster_name" in data.columns and data["cluster_name"].notna().all():
        data["segment_summary"] = data["cluster_name"].map(cluster_summary).fillna(data.get("segment_summary", "Cluster profile"))
        return data

    profiles = data.groupby("cluster")[FEATURE_COLUMNS].mean()
    score = (
        profiles["income"].rank()
        + profiles["gdpp"].rank()
        + profiles["life_expec"].rank()
        + profiles["health"].rank()
        - profiles["child_mort"].rank()
        - profiles["total_fer"].rank()
        - profiles["inflation"].rank()
    )
    ordered_clusters = list(score.sort_values().index)
    labels = ["Priority Support", "Growth Transition", "Advanced Economy"]
    mapping = {
        int(cluster_id): labels[index] if index < len(labels) else f"Cluster {cluster_id}"
        for index, cluster_id in enumerate(ordered_clusters)
    }
    data["cluster_name"] = data["cluster"].map(mapping)
    data["segment_summary"] = data["cluster_name"].map(cluster_summary)
    return data


def compute_scaled_centroids(scaled: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for cluster_id in sorted(np.unique(labels.astype(int))):
        mask = labels.astype(int) == int(cluster_id)
        centroid = scaled[mask].mean(axis=0)
        row = {"cluster": int(cluster_id)}
        row.update({column: float(value) for column, value in zip(FEATURE_COLUMNS, centroid)})
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_mapping_from_data(data: pd.DataFrame) -> dict[int, str]:
    mapping = (
        data[["cluster", "cluster_name"]]
        .drop_duplicates()
        .sort_values("cluster")
        .set_index("cluster")["cluster_name"]
        .to_dict()
    )
    return {int(key): str(value) for key, value in mapping.items()}


def nearest_cluster_prediction(
    scaled_row: np.ndarray,
    centroids: pd.DataFrame,
) -> tuple[int, float, pd.DataFrame]:
    centroid_matrix = centroids[FEATURE_COLUMNS].to_numpy(dtype=float)
    cluster_ids = centroids["cluster"].to_numpy(dtype=int)
    distances = np.linalg.norm(centroid_matrix - scaled_row.reshape(1, -1), axis=1)
    distances = np.maximum(distances, 1e-9)
    scores = 1 / np.power(distances, 3)
    probabilities = scores / scores.sum()
    best_index = int(np.argmax(probabilities))
    probability_data = pd.DataFrame(
        {
            "cluster": cluster_ids,
            "probability": probabilities,
            "distance": distances,
        }
    )
    return int(cluster_ids[best_index]), float(probabilities[best_index]), probability_data


def apply_plot_theme(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color="#243044"),
        margin=dict(l=18, r=18, t=58, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def html_card(title: str, value: str, caption: str = "", accent: str = "#2563eb") -> None:
    st.markdown(
        f"""
        <div class="glass-card metric-card" style="border-left-color: {accent};">
            <div class="metric-label">{escape(title)}</div>
            <div class="metric-value">{escape(value)}</div>
            <div class="metric-caption">{escape(caption)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_card(title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="feature-title">{escape(title)}</div>
            <div class="feature-copy">{escape(copy)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(text: str, tone: str) -> str:
    return f'<span class="status-pill pill-{tone}">{escape(text)}</span>'


def format_number(value: float, compact: bool = False) -> str:
    if pd.isna(value):
        return "N/A"
    if compact:
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:.1f}M"
        if abs(value) >= 1_000:
            return f"{value / 1_000:.1f}K"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def infer_cluster_tone(cluster_name: str) -> str:
    if cluster_name == "Advanced Economy":
        return "green"
    if cluster_name == "Growth Transition":
        return "amber"
    return "red"


def calculate_priority_score(values: dict[str, float], data: pd.DataFrame) -> float:
    ranges = {}
    for column in FEATURE_COLUMNS:
        min_value = float(data[column].min())
        max_value = float(data[column].max())
        ranges[column] = (min_value, max_value if max_value != min_value else min_value + 1.0)

    def normalize(column: str, higher_is_risk: bool = True) -> float:
        min_value, max_value = ranges[column]
        scaled = (float(values[column]) - min_value) / (max_value - min_value)
        scaled = float(np.clip(scaled, 0, 1))
        return scaled if higher_is_risk else 1 - scaled

    score = (
        0.22 * normalize("child_mort")
        + 0.16 * normalize("total_fer")
        + 0.14 * normalize("inflation")
        + 0.18 * normalize("income", higher_is_risk=False)
        + 0.20 * normalize("gdpp", higher_is_risk=False)
        + 0.10 * normalize("life_expec", higher_is_risk=False)
    )
    return round(score * 100, 1)


def recommendation_engine(cluster_name: str, values: dict[str, float], data: pd.DataFrame) -> list[str]:
    recommendations: list[str] = []

    if cluster_name == "Priority Support":
        recommendations.extend(
            [
                "Prioritize child survival, primary care coverage, and rural health access.",
                "Pair development financing with inflation controls and food-security monitoring.",
                "Use direct intervention programs until income, GDP per capita, and life expectancy move toward dataset medians.",
            ]
        )
    elif cluster_name == "Growth Transition":
        recommendations.extend(
            [
                "Invest in trade resilience, infrastructure quality, and workforce productivity.",
                "Protect health and education spend while improving macroeconomic stability.",
                "Use targeted financing and sector-level development programs rather than broad emergency intervention.",
            ]
        )
    else:
        recommendations.extend(
            [
                "Focus on innovation capacity, quality-of-life outcomes, and long-term fiscal resilience.",
                "Use this profile as a benchmark for peer comparison, partnerships, and market maturity analysis.",
                "Monitor inflation and import dependency for early signs of macroeconomic pressure.",
            ]
        )

    medians = data[FEATURE_COLUMNS].median()
    if values["child_mort"] > medians["child_mort"]:
        recommendations.append("Child mortality is above the dataset median; expand maternal and pediatric health interventions.")
    if values["inflation"] > medians["inflation"]:
        recommendations.append("Inflation is elevated; stress-test purchasing power and fiscal support assumptions.")
    if values["gdpp"] < medians["gdpp"]:
        recommendations.append("GDP per capita is below the dataset median; prioritize productivity and capital formation programs.")

    return recommendations[:5]


def build_prediction_report(
    values: dict[str, float],
    cluster_name: str,
    confidence: float,
    priority_score: float,
    probabilities: pd.DataFrame,
    recommendations: list[str],
) -> str:
    lines = [
        f"# {PROJECT_TITLE} Prediction Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Prediction Summary",
        f"- Predicted segment: {cluster_name}",
        f"- Confidence score: {confidence * 100:.2f}%",
        f"- Development priority score: {priority_score:.1f}/100",
        f"- Algorithm: {ALGORITHM_NAME}",
        "",
        "## Input Profile",
    ]
    for column in FEATURE_COLUMNS:
        config = FEATURE_CONFIG[column]
        lines.append(f"- {config['label']}: {values[column]:,.2f} {config['unit']}")

    lines.extend(["", "## Cluster Probability View"])
    for _, row in probabilities.iterrows():
        lines.append(f"- {row['cluster_name']}: {row['probability'] * 100:.2f}%")

    lines.extend(["", "## Recommendations"])
    for item in recommendations:
        lines.append(f"- {item}")

    return "\n".join(lines)


def hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-content">
                <div class="eyebrow">Enterprise Development Intelligence</div>
                <h1 class="hero-title">{escape(PROJECT_TITLE)}</h1>
                <p class="hero-subtitle">{escape(PROJECT_SUBTITLE)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home(data: pd.DataFrame, model: Any) -> None:
    hero()
    st.markdown('<div class="section-title">Executive Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">This production dashboard turns country development indicators into strategic segments for aid planning, macroeconomic benchmarking, and policy intelligence.</div>',
        unsafe_allow_html=True,
    )

    country_count = data["country"].nunique()
    avg_gdpp = data["gdpp"].mean()
    avg_life = data["life_expec"].mean()
    clusters = int(getattr(model, "n_clusters", data["cluster"].nunique()))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        html_card("Countries Analyzed", f"{country_count:,}", "Global development profiles", "#2563eb")
    with c2:
        html_card("AI Segments", f"{clusters}", "Hierarchical cluster model", "#0891b2")
    with c3:
        html_card("Average GDP Per Capita", f"${format_number(avg_gdpp, compact=True)}", "Dataset benchmark", "#15a46e")
    with c4:
        html_card("Average Life Expectancy", f"{avg_life:.1f} yrs", "Population health signal", "#f59e0b")

    st.markdown('<div class="section-title">Platform Capabilities</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        feature_card("Country Segmentation", "Groups countries into development profiles using nine health, trade, and macroeconomic indicators.")
    with b:
        feature_card("Decision Intelligence", "Converts cluster outcomes into confidence scores, priority meters, and targeted recommendations.")
    with c:
        feature_card("Interactive Analytics", "Explores distributions, correlations, outliers, and cluster behavior through responsive Plotly visuals.")

    left, right = st.columns([1.2, 1])
    with left:
        distribution = data["cluster_name"].value_counts().reset_index()
        distribution.columns = ["cluster_name", "countries"]
        fig = px.bar(
            distribution,
            x="cluster_name",
            y="countries",
            color="cluster_name",
            color_discrete_map=CLUSTER_COLORS,
            title="Country Distribution by Development Segment",
            text="countries",
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        st.plotly_chart(apply_plot_theme(fig, 390), use_container_width=True)
    with right:
        st.markdown('<div class="section-title">Technology Stack</div>', unsafe_allow_html=True)
        stack = [
            ("Streamlit", "Production dashboard and multi-page workflow UI"),
            ("Scikit-learn", "Agglomerative clustering and standardized features"),
            ("Plotly", "Interactive analytics and executive visuals"),
            ("Pandas", "Data validation, profiling, and insight generation"),
        ]
        for title, copy in stack:
            feature_card(title, copy)


def reset_prediction_inputs(data: pd.DataFrame, reset_template: bool = False) -> None:
    medians = data[FEATURE_COLUMNS].median()
    for column in FEATURE_COLUMNS:
        st.session_state[f"input_{column}"] = float(medians[column])
    if reset_template:
        st.session_state["country_template"] = "Manual profile"


def hydrate_country_template(data: pd.DataFrame, selected_country: str) -> None:
    if selected_country == "Manual profile":
        return
    row = data.loc[data["country"] == selected_country].iloc[0]
    for column in FEATURE_COLUMNS:
        st.session_state[f"input_{column}"] = float(row[column])


def ensure_prediction_state(data: pd.DataFrame) -> None:
    if "prediction_initialized" not in st.session_state:
        reset_prediction_inputs(data, reset_template=True)
        st.session_state["prediction_initialized"] = True


def render_prediction(data: pd.DataFrame, scaler: StandardScaler, centroids: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Country Segment Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Enter a development profile or load a country benchmark, then generate a hierarchical-segment assignment with confidence and recommendations.</div>',
        unsafe_allow_html=True,
    )

    ensure_prediction_state(data)
    country_options = ["Manual profile"] + sorted(data["country"].astype(str).unique().tolist())

    top_left, top_right = st.columns([2.2, 1])
    with top_left:
        selected_country = st.selectbox(
            "Load benchmark profile",
            country_options,
            key="country_template",
            help="Use a real country profile as a starting point, then adjust inputs if needed.",
        )
    with top_right:
        if st.button("Reset Inputs", use_container_width=True):
            reset_prediction_inputs(data)
            st.rerun()

    previous_country = st.session_state.get("previous_country_template")
    if selected_country != previous_country:
        hydrate_country_template(data, selected_country)
        st.session_state["previous_country_template"] = selected_country
        st.rerun()

    with st.form("prediction_form"):
        grid = st.columns(3)
        for index, column in enumerate(FEATURE_COLUMNS):
            series = data[column]
            config = FEATURE_CONFIG[column]
            min_value = float(series.min())
            max_value = float(series.max())
            median_value = float(series.median())
            step = 100.0 if column in {"income", "gdpp"} else 0.1
            widget_key = f"input_{column}"
            widget_kwargs = {
                "min_value": round(min_value * 0.2, 4) if min_value >= 0 else round(min_value * 1.5, 4),
                "max_value": round(max_value * 1.8 + 1, 4),
                "step": step,
                "help": config["help"],
                "key": widget_key,
            }
            if widget_key not in st.session_state:
                widget_kwargs["value"] = median_value
            with grid[index % 3]:
                st.number_input(
                    f"{config['label']} ({config['unit']})",
                    **widget_kwargs,
                )

        predict = st.form_submit_button("Predict Segment", use_container_width=True)

    if not predict and "last_prediction" not in st.session_state:
        st.info("Load a profile or enter custom indicators, then select Predict Segment.")
        return

    if predict:
        st.session_state["last_prediction"] = {
            column: float(st.session_state[f"input_{column}"]) for column in FEATURE_COLUMNS
        }

    values = st.session_state["last_prediction"]
    input_frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    scaled_row = scaler.transform(input_frame)[0]
    predicted_cluster, confidence, probabilities = nearest_cluster_prediction(scaled_row, centroids)
    cluster_map = cluster_mapping_from_data(data)
    cluster_name = cluster_map.get(predicted_cluster, f"Cluster {predicted_cluster}")
    probabilities["cluster_name"] = probabilities["cluster"].map(cluster_map).fillna(probabilities["cluster"].astype(str))
    priority_score = calculate_priority_score(values, data)
    recommendations = recommendation_engine(cluster_name, values, data)

    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
    result_col, gauge_col = st.columns([1.15, 1])
    with result_col:
        tone = infer_cluster_tone(cluster_name)
        st.markdown(
            f"""
            <div class="prediction-result">
                <div class="metric-label">Predicted Development Segment</div>
                <div class="metric-value">{escape(cluster_name)}</div>
                <div style="margin-top: 0.8rem;">{status_pill(f'{confidence * 100:.1f}% confidence', tone)}</div>
                <p class="section-copy" style="margin-top: 1rem; margin-bottom: 0;">
                    This profile is assigned to the nearest standardized hierarchical-cluster centroid.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        report = build_prediction_report(values, cluster_name, confidence, priority_score, probabilities, recommendations)
        st.download_button(
            "Download Prediction Report",
            data=report,
            file_name=f"{PROJECT_TITLE.lower().replace(' ', '_')}_prediction_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with gauge_col:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=priority_score,
                number={"suffix": "/100"},
                title={"text": "Development Priority Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 33], "color": "rgba(21,164,110,0.24)"},
                        {"range": [33, 66], "color": "rgba(245,158,11,0.26)"},
                        {"range": [66, 100], "color": "rgba(229,72,77,0.24)"},
                    ],
                },
            )
        )
        st.plotly_chart(apply_plot_theme(fig, 320), use_container_width=True)

    proba_col, rec_col = st.columns([1.1, 1])
    with proba_col:
        fig = px.bar(
            probabilities.sort_values("probability", ascending=True),
            x="probability",
            y="cluster_name",
            orientation="h",
            color="cluster_name",
            color_discrete_map=CLUSTER_COLORS,
            title="Probability Visualization",
            text=probabilities.sort_values("probability", ascending=True)["probability"].map(lambda x: f"{x * 100:.1f}%"),
        )
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(apply_plot_theme(fig, 390), use_container_width=True)

    with rec_col:
        st.markdown('<div class="section-title">Recommendation System</div>', unsafe_allow_html=True)
        for item in recommendations:
            feature_card("Recommended Action", item)


def render_analytics(data: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Explore development indicators, segment composition, correlations, distributions, and country-level relationships.</div>',
        unsafe_allow_html=True,
    )

    numeric_columns = FEATURE_COLUMNS
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Median Income", f"${data['income'].median():,.0f}")
    with k2:
        st.metric("Median GDP Per Capita", f"${data['gdpp'].median():,.0f}")
    with k3:
        st.metric("Median Life Expectancy", f"{data['life_expec'].median():.1f} yrs")
    with k4:
        st.metric("Median Child Mortality", f"{data['child_mort'].median():.1f}")

    top_row_left, top_row_right = st.columns([1.1, 1])
    with top_row_left:
        metric = st.selectbox("Distribution metric", numeric_columns, format_func=lambda x: FEATURE_CONFIG[x]["label"])
        fig = px.histogram(
            data,
            x=metric,
            color="cluster_name",
            marginal="box",
            nbins=34,
            color_discrete_map=CLUSTER_COLORS,
            title=f"{FEATURE_CONFIG[metric]['label']} Distribution",
        )
        st.plotly_chart(apply_plot_theme(fig, 430), use_container_width=True)

    with top_row_right:
        distribution = data["cluster_name"].value_counts().reset_index()
        distribution.columns = ["cluster_name", "countries"]
        fig = px.pie(
            distribution,
            names="cluster_name",
            values="countries",
            color="cluster_name",
            color_discrete_map=CLUSTER_COLORS,
            title="Segment Mix",
            hole=0.48,
        )
        fig.update_traces(textinfo="percent+label", pull=[0.02] * len(distribution))
        st.plotly_chart(apply_plot_theme(fig, 430), use_container_width=True)

    scatter_left, scatter_right = st.columns([1.1, 1])
    with scatter_left:
        x_axis = st.selectbox(
            "Scatter X-axis",
            numeric_columns,
            index=numeric_columns.index("gdpp"),
            format_func=lambda x: FEATURE_CONFIG[x]["label"],
        )
        y_axis = st.selectbox(
            "Scatter Y-axis",
            numeric_columns,
            index=numeric_columns.index("life_expec"),
            format_func=lambda x: FEATURE_CONFIG[x]["label"],
        )
        fig = px.scatter(
            data,
            x=x_axis,
            y=y_axis,
            color="cluster_name",
            size="income",
            hover_name="country",
            color_discrete_map=CLUSTER_COLORS,
            title=f"{FEATURE_CONFIG[y_axis]['label']} vs {FEATURE_CONFIG[x_axis]['label']}",
        )
        st.plotly_chart(apply_plot_theme(fig, 460), use_container_width=True)

    with scatter_right:
        bar_metric = st.selectbox(
            "Top country metric",
            numeric_columns,
            index=numeric_columns.index("income"),
            format_func=lambda x: FEATURE_CONFIG[x]["label"],
        )
        top_n = data.nlargest(12, bar_metric).sort_values(bar_metric, ascending=True)
        fig = px.bar(
            top_n,
            x=bar_metric,
            y="country",
            orientation="h",
            color="cluster_name",
            color_discrete_map=CLUSTER_COLORS,
            title=f"Top 12 Countries by {FEATURE_CONFIG[bar_metric]['label']}",
        )
        st.plotly_chart(apply_plot_theme(fig, 460), use_container_width=True)

    lower_left, lower_right = st.columns([1, 1])
    with lower_left:
        corr = data[numeric_columns].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap",
        )
        st.plotly_chart(apply_plot_theme(fig, 500), use_container_width=True)

    with lower_right:
        line_metric = st.selectbox(
            "Trend ranking metric",
            numeric_columns,
            index=numeric_columns.index("gdpp"),
            format_func=lambda x: FEATURE_CONFIG[x]["label"],
        )
        ranked = data.sort_values(line_metric, ascending=False).head(30).sort_values(line_metric)
        fig = px.line(
            ranked,
            x="country",
            y=line_metric,
            color="cluster_name",
            markers=True,
            color_discrete_map=CLUSTER_COLORS,
            title=f"Top 30 Ranked Countries: {FEATURE_CONFIG[line_metric]['label']}",
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(apply_plot_theme(fig, 500), use_container_width=True)


def outlier_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in FEATURE_COLUMNS:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((data[column] < lower) | (data[column] > upper)).sum())
        rows.append(
            {
                "feature": FEATURE_CONFIG[column]["label"],
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": count,
                "outlier_rate": count / len(data),
            }
        )
    return pd.DataFrame(rows).sort_values("outlier_count", ascending=False)


def render_data_insights(data: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Data Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Automated profiling for data quality, descriptive statistics, missingness, duplicates, data types, and outlier behavior.</div>',
        unsafe_allow_html=True,
    )

    missing_total = int(data.isna().sum().sum())
    duplicates = int(data.duplicated().sum())
    rows, cols = data.shape
    numeric_count = len(data.select_dtypes(include=np.number).columns)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        html_card("Dataset Shape", f"{rows:,} x {cols:,}", "Rows by columns", "#2563eb")
    with c2:
        html_card("Missing Values", f"{missing_total:,}", "Total null cells", "#e5484d" if missing_total else "#15a46e")
    with c3:
        html_card("Duplicate Records", f"{duplicates:,}", "Exact duplicate rows", "#f59e0b" if duplicates else "#15a46e")
    with c4:
        html_card("Numeric Columns", f"{numeric_count:,}", "Model-ready indicators", "#0891b2")

    tab_quality, tab_summary, tab_outliers, tab_preview = st.tabs(
        ["Quality Profile", "Statistical Summary", "Outlier Analysis", "Dataset Preview"]
    )

    with tab_quality:
        left, right = st.columns([1, 1])
        with left:
            missing = data.isna().sum().reset_index()
            missing.columns = ["column", "missing_values"]
            st.dataframe(missing, use_container_width=True, hide_index=True)
        with right:
            dtypes = pd.DataFrame({"column": data.columns, "data_type": data.dtypes.astype(str).values})
            st.dataframe(dtypes, use_container_width=True, hide_index=True)

    with tab_summary:
        st.dataframe(data[FEATURE_COLUMNS].describe().T, use_container_width=True)

    with tab_outliers:
        outliers = outlier_summary(data)
        left, right = st.columns([1, 1])
        with left:
            st.dataframe(outliers, use_container_width=True, hide_index=True)
        with right:
            fig = px.bar(
                outliers,
                x="outlier_count",
                y="feature",
                orientation="h",
                color="outlier_rate",
                color_continuous_scale="Blues",
                title="Outlier Count by Feature",
            )
            st.plotly_chart(apply_plot_theme(fig, 430), use_container_width=True)

    with tab_preview:
        search = st.text_input("Search country", "")
        preview = data.copy()
        if search.strip():
            preview = preview[preview["country"].astype(str).str.contains(search.strip(), case=False, na=False)]
        st.dataframe(preview, use_container_width=True, hide_index=True)


def clustering_metrics(data: pd.DataFrame, scaler: StandardScaler) -> dict[str, float | str]:
    scaled = scaler.transform(data[FEATURE_COLUMNS])
    labels = data["cluster"].to_numpy(dtype=int)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return {
            "silhouette": math.nan,
            "calinski": math.nan,
            "davies": math.nan,
            "accuracy": "N/A",
            "precision": "N/A",
            "recall": "N/A",
            "f1": "N/A",
        }
    return {
        "silhouette": float(silhouette_score(scaled, labels)),
        "calinski": float(calinski_harabasz_score(scaled, labels)),
        "davies": float(davies_bouldin_score(scaled, labels)),
        "accuracy": "N/A",
        "precision": "N/A",
        "recall": "N/A",
        "f1": "N/A",
    }


def build_centroid_assignment_matrix(
    data: pd.DataFrame,
    scaler: StandardScaler,
    centroids: pd.DataFrame,
) -> pd.DataFrame:
    scaled = scaler.transform(data[FEATURE_COLUMNS])
    assigned = []
    for row in scaled:
        cluster, _, _ = nearest_cluster_prediction(row, centroids)
        assigned.append(cluster)
    matrix = pd.crosstab(
        pd.Series(data["cluster"], name="Hierarchical label"),
        pd.Series(assigned, name="Nearest centroid"),
    )
    return matrix


def feature_separation(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in FEATURE_COLUMNS:
        overall_var = float(data[column].var(ddof=0))
        between = float(data.groupby("cluster")[column].mean().var(ddof=0))
        score = between / overall_var if overall_var else 0.0
        rows.append({"feature": FEATURE_CONFIG[column]["label"], "separation_score": score})
    return pd.DataFrame(rows).sort_values("separation_score", ascending=False)


def roc_separation_curves(
    data: pd.DataFrame,
    scaler: StandardScaler,
    centroids: pd.DataFrame,
) -> go.Figure:
    scaled = scaler.transform(data[FEATURE_COLUMNS])
    fig = go.Figure()
    for _, centroid_row in centroids.iterrows():
        cluster_id = int(centroid_row["cluster"])
        centroid_vector = centroid_row[FEATURE_COLUMNS].to_numpy(dtype=float)
        distance = np.linalg.norm(scaled - centroid_vector.reshape(1, -1), axis=1)
        score = -distance
        y_true = (data["cluster"].to_numpy(dtype=int) == cluster_id).astype(int)
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, score)
        curve_auc = auc(fpr, tpr)
        label = cluster_mapping_from_data(data).get(cluster_id, f"Cluster {cluster_id}")
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{label} AUC {curve_auc:.2f}",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Baseline",
            line=dict(dash="dash", color="#64748b"),
        )
    )
    fig.update_layout(title="Internal Cluster Separation ROC", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return apply_plot_theme(fig, 430)


def render_model_performance(data: pd.DataFrame, model: Any, scaler: StandardScaler, centroids: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Hierarchical clustering is unsupervised, so supervised metrics are displayed as not applicable while internal cluster quality metrics show segmentation strength.</div>',
        unsafe_allow_html=True,
    )

    metrics = clustering_metrics(data, scaler)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        html_card("Accuracy", str(metrics["accuracy"]), "No ground-truth class labels", "#64748b")
    with c2:
        html_card("Precision", str(metrics["precision"]), "Unsupervised target", "#64748b")
    with c3:
        html_card("Recall", str(metrics["recall"]), "Unsupervised target", "#64748b")
    with c4:
        html_card("F1 Score", str(metrics["f1"]), "Unsupervised target", "#64748b")

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        html_card("Silhouette Score", f"{metrics['silhouette']:.3f}", "Higher is better", "#2563eb")
    with q2:
        html_card("Calinski-Harabasz", f"{metrics['calinski']:.1f}", "Higher separation", "#0891b2")
    with q3:
        html_card("Davies-Bouldin", f"{metrics['davies']:.3f}", "Lower is better", "#15a46e")
    with q4:
        html_card("Linkage", str(getattr(model, "linkage", "ward")).title(), "Agglomerative model", "#f59e0b")

    left, right = st.columns([1, 1])
    with left:
        matrix = build_centroid_assignment_matrix(data, scaler, centroids)
        fig = px.imshow(
            matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Confusion Matrix View",
            labels=dict(x="Nearest Centroid", y="Hierarchical Label", color="Countries"),
        )
        st.plotly_chart(apply_plot_theme(fig, 430), use_container_width=True)
    with right:
        st.plotly_chart(roc_separation_curves(data, scaler, centroids), use_container_width=True)

    st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
    importance = feature_separation(data)
    fig = px.bar(
        importance.sort_values("separation_score", ascending=True),
        x="separation_score",
        y="feature",
        orientation="h",
        color="separation_score",
        color_continuous_scale="Teal",
        title="Feature Separation Signal",
    )
    st.plotly_chart(apply_plot_theme(fig, 470), use_container_width=True)


def render_about(data: pd.DataFrame, model: Any) -> None:
    st.markdown('<div class="section-title">About Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">A production-ready Streamlit application built around the supplied hierarchical clustering notebook and project-state pickle.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1])
    with left:
        feature_card("Project Objective", "Segment countries by development maturity using macroeconomic, trade, fertility, mortality, health, and GDP indicators.")
        feature_card("Machine Learning Algorithm", f"{ALGORITHM_NAME} using a fitted AgglomerativeClustering model and StandardScaler from the provided pickle.")
        feature_card("Prediction Target", TARGET_NAME)
    with right:
        html_card("Dataset Rows", f"{len(data):,}", "Country profiles", "#2563eb")
        html_card("Input Features", f"{len(FEATURE_COLUMNS)}", "Model indicators", "#0891b2")
        html_card("Cluster Count", f"{int(getattr(model, 'n_clusters', data['cluster'].nunique()))}", "Development segments", "#15a46e")

    st.markdown('<div class="section-title">Input Features</div>', unsafe_allow_html=True)
    feature_table = pd.DataFrame(
        [
            {
                "feature": column,
                "label": config["label"],
                "unit": config["unit"],
                "description": config["help"],
            }
            for column, config in FEATURE_CONFIG.items()
        ]
    )
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Packaged Files</div>', unsafe_allow_html=True)
    files = pd.DataFrame(
        [
            {"file": "app.py", "purpose": "Streamlit production dashboard"},
            {"file": "requirements.txt", "purpose": "Deployment dependencies"},
            {"file": "README.md", "purpose": "Run guide and project documentation"},
            {"file": "Hierarchical.ipynb", "purpose": "Original provided notebook copy"},
            {"file": "hierarchical_clustering_model.pkl", "purpose": "Original provided pickle copy renamed by algorithm"},
            {"file": "dataset.csv", "purpose": "Clustered country development dataset generated from the pickle state"},
        ]
    )
    st.dataframe(files, use_container_width=True, hide_index=True)


def render_sidebar() -> str:
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-title">{escape(PROJECT_TITLE)}</div>
            <div class="sidebar-subtitle">Hierarchical country segmentation platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Prediction",
            "Analytics Dashboard",
            "Data Insights",
            "Model Performance",
            "About Project",
        ],
    )


def main() -> None:
    inject_css()
    try:
        data, model, scaler, centroids = get_runtime_objects()
    except Exception as exc:
        st.error(f"Application failed to initialize: {exc}")
        st.stop()

    page = render_sidebar()

    if page == "Home":
        render_home(data, model)
    elif page == "Prediction":
        render_prediction(data, scaler, centroids)
    elif page == "Analytics Dashboard":
        render_analytics(data)
    elif page == "Data Insights":
        render_data_insights(data)
    elif page == "Model Performance":
        render_model_performance(data, model, scaler, centroids)
    else:
        render_about(data, model)


if __name__ == "__main__":
    main()
