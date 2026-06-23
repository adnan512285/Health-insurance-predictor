"""
========================================================================================
 INSURANCE COST PREDICTION SYSTEM
 AI-Powered Healthcare Insurance Analytics Dashboard
========================================================================================

A production-ready Streamlit application that combines:
  - Exploratory Data Analysis (EDA)
  - Interactive Plotly visualizations
  - Business insight dashboards
  - Machine Learning model performance evaluation
  - A live prediction center backed by a pre-trained Random Forest model
  - Exportable reports

Author : Senior ML Engineer / Data Scientist / UI-UX Designer (Streamlit Expert)
Notes  : - Place `insurance_model.pkl`, `insurance.csv` and (optionally) `scaler.pkl`
           in the same directory as this script.
         - The model was trained on the following 9 engineered features, in this
           EXACT order:
               ['age', 'sex', 'bmi', 'children', 'smoker',
                'northeast', 'northwest', 'southeast', 'southwest']
           where sex (female=0, male=1), smoker (no=0, yes=1) and region is
           one-hot encoded across all four regions.
========================================================================================
"""

import os
import glob
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, learning_curve, validation_curve
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.base import clone

warnings.filterwarnings("ignore")

# ========================================================================================
# 1. PAGE CONFIGURATION
# ========================================================================================
st.set_page_config(
    page_title="Insurance Cost Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------------
# Exact column order the trained model expects.
MODEL_FEATURES = [
    "age", "sex", "bmi", "children", "smoker",
    "northeast", "northwest", "southeast", "southwest",
]

REGION_COLUMNS = ["northeast", "northwest", "southeast", "southwest"]

# Search candidates so the app "just works" whether files keep their original
# uploaded names or are renamed to the conventional names.
DATA_CANDIDATES = ["insurance.csv"] + glob.glob("*insurance*.csv") + glob.glob("*.csv")
MODEL_CANDIDATES = ["insurance_model.pkl", "model.pkl"] + glob.glob("*model*.pkl") + glob.glob("*.pkl")
SCALER_CANDIDATES = ["scaler.pkl"] + glob.glob("*scaler*.pkl")

PRIMARY_COLOR = "#6366F1"   # Indigo
SECONDARY_COLOR = "#06B6D4"  # Cyan
ACCENT_COLOR = "#F59E0B"     # Amber
SUCCESS_COLOR = "#10B981"    # Emerald
DANGER_COLOR = "#EF4444"     # Red

PLOTLY_TEMPLATE = "plotly_dark"
COLOR_SEQUENCE = px.colors.qualitative.Vivid


def hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    """Convert '#RRGGBB' to 'rgba(r,g,b,a)'.

    Plotly's color validators reject 8-digit hex (e.g. '#EF444433'), so any
    semi-transparent color used in figures (gauge steps, fills, etc.) must
    go through this helper instead of string-concatenating an alpha suffix.
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ========================================================================================
# 2. CUSTOM CSS — GRADIENT BACKGROUND, GLASSMORPHISM, PREMIUM TYPOGRAPHY
# ========================================================================================
def inject_custom_css(dark_mode: bool = True) -> None:
    """Inject custom CSS for a premium, modern SaaS-style look & feel."""

    if dark_mode:
        bg_gradient = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
        card_bg = "rgba(255, 255, 255, 0.06)"
        card_border = "rgba(255, 255, 255, 0.12)"
        text_color = "#F1F5F9"
        sub_text_color = "#94A3B8"
    else:
        bg_gradient = "linear-gradient(135deg, #e0eafc 0%, #cfdef3 50%, #f5f7fa 100%)"
        card_bg = "rgba(255, 255, 255, 0.55)"
        card_border = "rgba(255, 255, 255, 0.85)"
        text_color = "#1E293B"
        sub_text_color = "#475569"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"]  {{
            font-family: 'Inter', 'Poppins', sans-serif;
        }}

        /* ---------- Crisp text rendering (fixes blurry headings/labels) ---------- */
        html {{
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
            text-rendering: optimizeLegibility;
        }}
        * {{
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }}
        /* Prevent backdrop-filter blur from bleeding into card text/headings */
        .glass-card, .kpi-card {{
            isolation: isolate;
            transform: translateZ(0);
        }}
        .glass-card *, .kpi-card * {{
            backdrop-filter: none;
            -webkit-backdrop-filter: none;
        }}

        /* ---------- App background ---------- */
        .stApp {{
            background: {bg_gradient};
            background-attachment: fixed;
            color: {text_color};
        }}

        /* ---------- Headings ---------- */
        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Poppins', sans-serif !important;
            color: {text_color} !important;
            letter-spacing: 0.3px;
        }}
        p, span, label, .stMarkdown {{
            color: {text_color};
        }}

        /* ---------- Hero header ---------- */
        .hero-container {{
            background: linear-gradient(120deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
            border-radius: 22px;
            padding: 2.4rem 2.2rem;
            margin-bottom: 1.6rem;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.35);
            position: relative;
            overflow: hidden;
            animation: fadeInDown 0.8s ease-out;
        }}
        .hero-container::after {{
            content: "";
            position: absolute;
            top: -50%; right: -10%;
            width: 320px; height: 320px;
            background: rgba(255,255,255,0.10);
            border-radius: 50%;
        }}
        .hero-title {{
            font-size: 2.6rem;
            font-weight: 800;
            color: #ffffff !important;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .hero-subtitle {{
            font-size: 1.05rem;
            color: rgba(255,255,255,0.9) !important;
            margin-top: 6px;
            font-weight: 400;
        }}

        /* ---------- Glass card ---------- */
        .glass-card {{
            background: {card_bg};
            border-radius: 18px;
            border: 1px solid {card_border};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            padding: 1.3rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 24px rgba(0,0,0,0.18);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            animation: fadeInUp 0.6s ease-out;
        }}
        .glass-card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 10px 32px rgba(0,0,0,0.28);
        }}

        /* ---------- KPI cards ---------- */
        .kpi-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 16px;
            backdrop-filter: blur(14px);
            padding: 1.1rem 1.2rem;
            text-align: left;
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            box-shadow: 0 4px 18px rgba(0,0,0,0.15);
            animation: fadeInUp 0.7s ease-out;
            height: 100%;
        }}
        .kpi-card:hover {{
            transform: translateY(-5px) scale(1.01);
            box-shadow: 0 12px 28px rgba(0,0,0,0.25);
        }}
        .kpi-icon {{
            font-size: 1.8rem;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 1.9rem;
            font-weight: 800;
            color: {text_color};
            margin: 0;
            font-family: 'Poppins', sans-serif;
        }}
        .kpi-label {{
            font-size: 0.85rem;
            color: {sub_text_color};
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
            margin-top: 2px;
        }}
        .kpi-delta {{
            font-size: 0.8rem;
            margin-top: 4px;
            font-weight: 600;
        }}

        /* ---------- Section title ---------- */
        .section-title {{
            font-size: 1.5rem;
            font-weight: 700;
            margin-top: 0.6rem;
            margin-bottom: 0.8rem;
            padding-bottom: 0.4rem;
            border-bottom: 2px solid {PRIMARY_COLOR}55;
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        /* ---------- Badges ---------- */
        .risk-badge {{
            display: inline-block;
            padding: 6px 18px;
            border-radius: 30px;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.5px;
        }}
        .risk-low {{ background: rgba(16,185,129,0.18); color: {SUCCESS_COLOR}; border: 1px solid {SUCCESS_COLOR}; }}
        .risk-medium {{ background: rgba(245,158,11,0.18); color: {ACCENT_COLOR}; border: 1px solid {ACCENT_COLOR}; }}
        .risk-high {{ background: rgba(239,68,68,0.18); color: {DANGER_COLOR}; border: 1px solid {DANGER_COLOR}; }}

        /* ---------- Prediction result ---------- */
        .prediction-amount {{
            font-size: 3.2rem;
            font-weight: 800;
            font-family: 'Poppins', sans-serif;
            background: linear-gradient(120deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0.2rem 0;
        }}

        /* ---------- Insight box ---------- */
        .insight-box {{
            background: linear-gradient(120deg, {PRIMARY_COLOR}22, {SECONDARY_COLOR}22);
            border-left: 4px solid {PRIMARY_COLOR};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin: 0.5rem 0;
            font-size: 0.95rem;
        }}

        /* ---------- Buttons ---------- */
        .stButton > button {{
            background: linear-gradient(120deg, {PRIMARY_COLOR}, {SECONDARY_COLOR});
            color: #ffffff;
            border: none;
            border-radius: 12px;
            padding: 0.7rem 1.6rem;
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: 1px;
            transition: all 0.25s ease;
            box-shadow: 0 4px 14px rgba(99,102,241,0.35);
        }}
        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 22px rgba(99,102,241,0.5);
            filter: brightness(1.08);
        }}

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(15,12,41,0.92) 0%, rgba(48,43,99,0.92) 100%);
        }}
        section[data-testid="stSidebar"] * {{
            color: #F1F5F9 !important;
        }}

        /* ---------- Tabs ---------- */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: {card_bg};
            border-radius: 12px 12px 0 0;
            padding: 10px 18px;
            font-weight: 600;
            border: 1px solid {card_border};
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(120deg, {PRIMARY_COLOR}, {SECONDARY_COLOR}) !important;
            color: #ffffff !important;
        }}

        /* ---------- Dataframe ---------- */
        [data-testid="stDataFrame"] {{
            border-radius: 14px;
            overflow: hidden;
        }}

        /* ---------- Animations ---------- */
        @keyframes fadeInDown {{
            from {{ opacity: 0; transform: translateY(-18px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(18px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        /* ---------- File Uploader (fix blur) ---------- */
        [data-testid="stFileUploader"] {{
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            filter: none !important;
        }}
        [data-testid="stFileUploader"] * {{
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            filter: none !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: rgba(99, 102, 241, 0.08) !important;
            border: 2px dashed {PRIMARY_COLOR} !important;
            border-radius: 12px !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            filter: none !important;
        }}
        [data-testid="stFileUploaderDropzone"] * {{
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            filter: none !important;
            color: #F1F5F9 !important;
        }}

        /* ---------- Footer ---------- */
        .app-footer {{
            text-align: center;
            padding: 1.2rem 0 0.4rem 0;
            color: {sub_text_color};
            font-size: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ========================================================================================
# 3. DATA / MODEL LOADING  (cached for performance)
# ========================================================================================
REQUIRED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]


def _read_csv_robust(path_or_buffer) -> pd.DataFrame:
    """Read a CSV that may use a BOM or a non-comma delimiter (e.g. ';' or tab),
    which otherwise causes every column to look 'missing'."""
    try:
        df = pd.read_csv(path_or_buffer, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        try:
            if hasattr(path_or_buffer, "seek"):
                path_or_buffer.seek(0)
        except Exception:
            pass
        df = pd.read_csv(path_or_buffer, encoding="utf-8-sig")

    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
        .str.lower()
    )
    return df


def load_data(uploaded_file=None) -> pd.DataFrame:
    """Load the insurance dataset.

    Priority:
      1. A user-uploaded CSV (drag & drop in the sidebar), if provided.
      2. The first matching CSV found on disk (bundled sample dataset).
    """
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
        return _read_csv_robust(uploaded_file)

    for path in DATA_CANDIDATES:
        if os.path.exists(path):
            return _read_csv_robust(path)
    raise FileNotFoundError(
        "Could not locate 'insurance.csv'. Please place the dataset in the app directory "
        "or upload your own CSV from the sidebar."
    )


def validate_dataset(df: pd.DataFrame):
    """Check that an uploaded/loaded dataframe matches the schema the model expects.

    Returns (is_valid, message). `message` is empty on success, otherwise it
    explains exactly what is missing / unexpected so the user can fix their CSV.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, (
            f"Your CSV is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    bad_sex = set(df["sex"].astype(str).str.lower().unique()) - {"male", "female"}
    if bad_sex:
        return False, f"Column 'sex' must only contain 'male'/'female'. Found: {sorted(bad_sex)}."

    bad_smoker = set(df["smoker"].astype(str).str.lower().unique()) - {"yes", "no"}
    if bad_smoker:
        return False, f"Column 'smoker' must only contain 'yes'/'no'. Found: {sorted(bad_smoker)}."

    bad_region = set(df["region"].astype(str).str.lower().unique()) - set(REGION_COLUMNS)
    if bad_region:
        return False, (
            f"Column 'region' must only contain {REGION_COLUMNS}. Found unexpected value(s): "
            f"{sorted(bad_region)}."
        )

    for col in ["age", "bmi", "children", "charges"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            return False, f"Column '{col}' must be numeric."

    return True, ""


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the pre-trained ML model (pickle)."""
    for path in MODEL_CANDIDATES:
        if os.path.exists(path) and path.lower().endswith(".pkl") and "scaler" not in path.lower():
            try:
                import pickle
                with open(path, "rb") as f:
                    model = pickle.load(f)
                return model, path
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
    return None, None


@st.cache_resource(show_spinner=False)
def load_scaler():
    """Load an optional scaler.pkl if present. Returns None if not found."""
    for path in SCALER_CANDIDATES:
        if os.path.exists(path):
            try:
                import pickle
                with open(path, "rb") as f:
                    scaler = pickle.load(f)
                return scaler, path
            except Exception:  # noqa: BLE001
                continue
    return None, None


@st.cache_resource(show_spinner=False)
def train_fallback_model(df_encoded: pd.DataFrame):
    """Train a RandomForestRegressor on the fly when no `.pkl` model file is
    found, so Model Performance & Prediction Center keep working out of the box.
    """
    from sklearn.ensemble import RandomForestRegressor
    X = df_encoded[MODEL_FEATURES]
    y = df_encoded["charges"]
    model = RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model


# ========================================================================================
# 4. PRE-PROCESSING HELPERS
# ========================================================================================
@st.cache_data(show_spinner=False)
def encode_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Transform the raw dataframe into the exact numeric feature space the model expects."""
    df_enc = df.copy()
    df_enc["sex"] = df_enc["sex"].astype(str).str.lower().map({"female": 0, "male": 1}).astype(int)
    df_enc["smoker"] = df_enc["smoker"].astype(str).str.lower().map({"no": 0, "yes": 1}).astype(int)
    df_enc["region"] = df_enc["region"].astype(str).str.lower()

    for col in REGION_COLUMNS:
        df_enc[col] = (df_enc["region"] == col).astype(int)

    df_enc = df_enc.drop(columns=["region"])
    ordered_cols = MODEL_FEATURES + (["charges"] if "charges" in df_enc.columns else [])
    return df_enc[ordered_cols]


def encode_single_input(age, sex, bmi, children, smoker, region) -> pd.DataFrame:
    """Build a single-row dataframe in the exact column order the model expects."""
    row = {feat: 0 for feat in MODEL_FEATURES}
    row["age"] = age
    row["sex"] = 1 if sex == "male" else 0
    row["bmi"] = bmi
    row["children"] = children
    row["smoker"] = 1 if smoker == "yes" else 0
    row[region] = 1
    return pd.DataFrame([row])[MODEL_FEATURES]


def apply_scaler_if_available(X: pd.DataFrame, scaler) -> pd.DataFrame:
    """Apply a scaler to numeric columns (age, bmi, children) if a scaler was loaded.

    NOTE: Random Forest / tree-based models generally do not require feature
    scaling. This function is only applied if a scaler.pkl was actually found,
    on the assumption it was fit on the ['age', 'bmi', 'children'] columns.
    Adjust this mapping if your scaler was fit differently.
    """
    if scaler is None:
        return X
    try:
        X_scaled = X.copy()
        numeric_cols = ["age", "bmi", "children"]
        X_scaled[numeric_cols] = scaler.transform(X[numeric_cols])
        return X_scaled
    except Exception:
        # If the scaler shape/columns don't match, fall back to unscaled data.
        return X


# ========================================================================================
# 5. ANALYTICS / METRICS HELPERS
# ========================================================================================
@st.cache_data(show_spinner=False)
def get_eda_summary(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "n_features": df.shape[1] - 1,  # excluding target
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str),
    }


@st.cache_data(show_spinner=False)
def evaluate_model(_model, df_encoded: pd.DataFrame):
    """Split the data, run predictions, and compute regression metrics.

    A held-out test split (80/20, random_state=42) of the provided dataset is
    used since the original train/test split used during training is not
    available alongside the pickled model.
    """
    X = df_encoded[MODEL_FEATURES]
    y = df_encoded["charges"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    y_pred = _model.predict(X_test)

    metrics = {
        "R2 Score": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAPE": mean_absolute_percentage_error(y_test, y_pred) * 100,
    }
    return metrics, X_train, X_test, y_train, y_test, y_pred


@st.cache_data(show_spinner=False)
def compute_mutual_info(df_encoded: pd.DataFrame) -> pd.DataFrame:
    X = df_encoded[MODEL_FEATURES]
    y = df_encoded["charges"]
    discrete_idx = [MODEL_FEATURES.index(c) for c in ["sex", "smoker"] + REGION_COLUMNS]
    mi = mutual_info_regression(X, y, discrete_features=discrete_idx, random_state=42)
    return pd.DataFrame({"Feature": MODEL_FEATURES, "Mutual Information": mi}).sort_values(
        "Mutual Information", ascending=False
    )


def get_feature_importance(_model) -> pd.DataFrame:
    if hasattr(_model, "feature_importances_"):
        imp = _model.feature_importances_
        df_imp = pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": imp})
        return df_imp.sort_values("Importance", ascending=False)
    return pd.DataFrame(columns=["Feature", "Importance"])


@st.cache_data(show_spinner=False)
def compute_learning_curve(_model, df_encoded: pd.DataFrame):
    X = df_encoded[MODEL_FEATURES]
    y = df_encoded["charges"]
    try:
        estimator = clone(_model)
    except Exception:
        estimator = _model
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=5, scoring="r2",
        train_sizes=np.linspace(0.1, 1.0, 6), random_state=42, n_jobs=-1,
    )
    return train_sizes, train_scores, test_scores


@st.cache_data(show_spinner=False)
def compute_validation_curve(_model, df_encoded: pd.DataFrame):
    X = df_encoded[MODEL_FEATURES]
    y = df_encoded["charges"]
    params = _model.get_params() if hasattr(_model, "get_params") else {}

    if "n_estimators" in params:
        param_name, param_range = "n_estimators", [10, 25, 50, 75, 100, 150, 200]
    elif "max_depth" in params:
        param_name, param_range = "max_depth", [2, 4, 6, 8, 10, 12, 15]
    else:
        return None, None, None, None

    try:
        estimator = clone(_model)
    except Exception:
        estimator = _model

    train_scores, test_scores = validation_curve(
        estimator, X, y, param_name=param_name, param_range=param_range,
        cv=5, scoring="r2", n_jobs=-1,
    )
    return param_name, param_range, train_scores, test_scores


def risk_category(charge: float, df: pd.DataFrame) -> str:
    q33, q66 = df["charges"].quantile([0.33, 0.66])
    if charge <= q33:
        return "Low Risk"
    elif charge <= q66:
        return "Medium Risk"
    return "High Risk"


def confidence_from_forest(_model, X_input: pd.DataFrame, prediction: float):
    """Estimate a confidence band & score using the variance across an ensemble's trees."""
    if hasattr(_model, "estimators_"):
        try:
            tree_preds = np.array([est.predict(X_input)[0] for est in _model.estimators_])
            std = tree_preds.std()
            mean_pred = tree_preds.mean()
            cv = std / mean_pred if mean_pred != 0 else 0
            confidence_score = max(0.0, min(100.0, 100 * (1 - cv)))
            return std, confidence_score
        except Exception:
            return None, None
    return None, None


# ========================================================================================
# 6. CACHED FIGURE / FORMAT HELPERS
# ========================================================================================
def fmt_currency(value: float) -> str:
    return f"${value:,.2f}"


def safe_scatter_with_trend(df, x, y, color, hover_data, title, color_seq):
    """Scatter plot with an OLS trendline if statsmodels is available, else a plain scatter."""
    try:
        fig = px.scatter(df, x=x, y=y, color=color, trendline="ols",
                          color_discrete_sequence=color_seq, hover_data=hover_data, title=title)
    except Exception:
        fig = px.scatter(df, x=x, y=y, color=color,
                          color_discrete_sequence=color_seq, hover_data=hover_data, title=title)
    return fig


def styled_plot(fig, height=420):
    """Apply a polished, theme-aware style so titles/axis labels stay crisp
    and legible in both dark and light modes (and across subplot axes)."""
    dark = st.session_state.get("dark_mode", True)
    template = "plotly_dark" if dark else "plotly_white"
    font_color = "#F1F5F9" if dark else "#1E293B"
    grid_color = "rgba(255,255,255,0.10)" if dark else "rgba(15,23,42,0.10)"

    fig.update_layout(
        template=template,
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13, color=font_color),
        title=dict(font=dict(family="Poppins, sans-serif", size=17, color=font_color), x=0.01, xanchor="left"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=font_color, size=12)),
        hoverlabel=dict(font=dict(family="Inter, sans-serif", size=12)),
    )
    # update_xaxes/yaxes apply to ALL axes, including subplot grids,
    # which keeps every label sharp & readable instead of relying on the
    # single top-level xaxis/yaxis (which plotly_dark can leave low-contrast).
    fig.update_xaxes(
        gridcolor=grid_color, zerolinecolor=grid_color,
        title_font=dict(size=13, color=font_color),
        tickfont=dict(size=11, color=font_color),
        showline=True, linecolor=grid_color,
    )
    fig.update_yaxes(
        gridcolor=grid_color, zerolinecolor=grid_color,
        title_font=dict(size=13, color=font_color),
        tickfont=dict(size=11, color=font_color),
        showline=True, linecolor=grid_color,
    )
    # Subplot titles (annotations) also need an explicit, theme-matching color.
    if fig.layout.annotations:
        fig.update_annotations(font=dict(family="Poppins, sans-serif", size=13, color=font_color))
    return fig


def build_executive_dashboard(metrics, y_test, y_pred, imp_df):
    """Build a single, high-level 'executive summary' dashboard figure that
    combines accuracy, fit quality, error distribution and the top cost
    drivers — designed to be the headline visual of the Model Performance tab.
    """
    residuals = y_test.values - y_pred
    r2_pct = max(0.0, min(100.0, metrics["R2 Score"] * 100))

    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{"type": "domain"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
        ],
        subplot_titles=(
            "Overall Model Accuracy (R²)",
            "Actual vs. Predicted Charges",
            "Residual (Error) Distribution",
            "Top 5 Cost Drivers (Feature Importance)",
        ),
        column_widths=[0.32, 0.68],
        row_heights=[0.42, 0.58],
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    # ---- 1. Accuracy gauge ----
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=r2_pct,
            number={"suffix": "%", "font": {"size": 36, "family": "Poppins, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": PRIMARY_COLOR, "thickness": 0.35},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": hex_to_rgba(DANGER_COLOR, 0.2)},
                    {"range": [60, 85], "color": hex_to_rgba(ACCENT_COLOR, 0.2)},
                    {"range": [85, 100], "color": hex_to_rgba(SUCCESS_COLOR, 0.2)},
                ],
            },
        ),
        row=1, col=1,
    )

    # ---- 2. Actual vs Predicted scatter + perfect-fit line ----
    fig.add_trace(
        go.Scatter(
            x=y_test, y=y_pred, mode="markers", name="Predictions",
            marker=dict(color=PRIMARY_COLOR, size=6, opacity=0.55,
                         line=dict(width=0.5, color=SECONDARY_COLOR)),
        ),
        row=1, col=2,
    )
    min_v = float(min(y_test.min(), y_pred.min()))
    max_v = float(max(y_test.max(), y_pred.max()))
    fig.add_trace(
        go.Scatter(
            x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="Perfect Prediction",
            line=dict(color=DANGER_COLOR, dash="dash", width=2.5),
        ),
        row=1, col=2,
    )

    # ---- 3. Residual histogram ----
    fig.add_trace(
        go.Histogram(
            x=residuals, name="Residuals", nbinsx=30,
            marker=dict(color=SECONDARY_COLOR, line=dict(color="rgba(0,0,0,0.15)", width=0.5)),
        ),
        row=2, col=1,
    )
    # NOTE: fig.add_vline(..., row=2, col=1) is NOT used here because it
    # internally scans every trace for an 'xaxis' property — and the
    # go.Indicator trace (a "domain" type, added above) has no such
    # property, which raises PlotlyKeyError. Instead we resolve the exact
    # axis references for this subplot and add the shape directly.
    _subplot_ref = fig.get_subplot(row=2, col=1)
    _xref = _subplot_ref.trace_kwargs["xaxis"]
    _yref = _subplot_ref.trace_kwargs["yaxis"]
    fig.add_shape(
        type="line",
        xref=_xref, x0=0, x1=0,
        yref=f"{_yref} domain", y0=0, y1=1,
        line=dict(color=DANGER_COLOR, dash="dash", width=1.5),
    )

    # ---- 4. Top feature importance ----
    if imp_df is not None and not imp_df.empty:
        top5 = imp_df.head(5).sort_values("Importance")
        fig.add_trace(
            go.Bar(
                x=top5["Importance"], y=top5["Feature"], orientation="h", name="Importance",
                marker=dict(color=top5["Importance"], colorscale="Plasma"),
                text=[f"{v:.3f}" for v in top5["Importance"]], textposition="outside",
            ),
            row=2, col=2,
        )
    else:
        fig.add_annotation(
            text="Feature importance not available for this model type",
            xref="x4 domain", yref="y4 domain", x=0.5, y=0.5, showarrow=False, row=2, col=2,
        )

    fig.update_xaxes(title_text="Actual Charges ($)", row=1, col=2)
    fig.update_yaxes(title_text="Predicted Charges ($)", row=1, col=2)
    fig.update_xaxes(title_text="Residual ($)", row=2, col=1)
    fig.update_yaxes(title_text="Count", row=2, col=1)
    fig.update_xaxes(title_text="Importance", row=2, col=2)

    fig.update_layout(
        title=dict(text="🏆 Executive Model Performance Dashboard"),
        showlegend=False,
    )
    return fig


def kpi_card(icon: str, label: str, value: str, delta: str = "", delta_color: str = SUCCESS_COLOR):
    delta_html = f'<div class="kpi-delta" style="color:{delta_color};">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-label">{label}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ========================================================================================
# 7. APP STATE INITIALIZATION
# ========================================================================================
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "prediction_made" not in st.session_state:
    st.session_state.prediction_made = False
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = None


# ========================================================================================
# 8. LOAD DATA & MODEL
# ========================================================================================
inject_custom_css(st.session_state.dark_mode)

# ---- 8a. Sidebar branding + drag & drop CSV upload (rendered first so the
#          uploaded file is available before the rest of the app loads data) ----
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 0.6rem 0 1rem 0;">
            <div style="font-size:3rem;">🏥</div>
            <div style="font-size:1.3rem; font-weight:800; font-family:'Poppins',sans-serif;">
                InsureAI Analytics
            </div>
            <div style="font-size:0.8rem; opacity:0.7;">Premium Insurance Intelligence Suite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("#### 📤 Upload Your Dataset")
    uploaded_file = st.file_uploader(
        "Drag & drop a CSV file here, or click to browse",
        type=["csv"],
        key="csv_uploader",
        help="Required columns: " + ", ".join(REQUIRED_COLUMNS),
    )
    st.caption(
        "Upload your own insurance CSV to check the model's accuracy & predictions on "
        "**your** data. If nothing is uploaded, the bundled sample dataset is used."
    )

data_load_error = None
model_load_error = None
upload_warning = None
using_uploaded_data = False

uploaded_df = None
if uploaded_file is not None:
    try:
        uploaded_df = load_data(uploaded_file)
        is_valid, validation_msg = validate_dataset(uploaded_df)
        if is_valid:
            using_uploaded_data = True
        else:
            upload_warning = validation_msg
            uploaded_df = None
    except Exception as exc:  # noqa: BLE001
        upload_warning = f"Could not read the uploaded CSV: {exc}"
        uploaded_df = None

if uploaded_df is not None:
    df_raw = uploaded_df
    data_load_error = None
else:
    df_raw = None
    data_load_error = None  # Not an error — just waiting for upload

model, model_path = (None, None)
scaler, scaler_path = (None, None)
try:
    model, model_path = load_model()
except Exception as exc:  # noqa: BLE001
    model_load_error = str(exc)

try:
    scaler, scaler_path = load_scaler()
except Exception:
    scaler, scaler_path = None, None

if df_raw is not None:
    try:
        df_encoded = encode_dataset(df_raw)
        encode_error = None
    except Exception as exc:  # noqa: BLE001
        df_encoded = None
        encode_error = str(exc)
else:
    df_encoded = None
    encode_error = None

# If no pre-trained .pkl model was found, train one automatically on the
# active dataset — BUT ONLY if the user has uploaded their own CSV.
# We never auto-train on disk data to avoid running before user interaction.
model_auto_trained = False
if model is None and df_encoded is not None and using_uploaded_data:
    try:
        with st.spinner("⏳ No model file found — training a RandomForest model on your dataset..."):
            model = train_fallback_model(df_encoded)
        model_path = "auto-trained (RandomForestRegressor)"
        scaler, scaler_path = None, None  # auto-trained model expects raw, unscaled features
        model_auto_trained = True
    except Exception as exc:  # noqa: BLE001
        model_load_error = f"Could not auto-train a fallback model: {exc}"


# ========================================================================================
# 9. SIDEBAR (continued) — status, theme & filters
# ========================================================================================
with st.sidebar:
    st.markdown("---")

    # Theme toggle
    dark_toggle = st.toggle("🌙 Dark Theme", value=st.session_state.dark_mode)
    if dark_toggle != st.session_state.dark_mode:
        st.session_state.dark_mode = dark_toggle
        st.rerun()

    st.markdown("---")
    st.markdown("#### 📦 System Status")

    if using_uploaded_data:
        st.success(f"✅ Using your uploaded dataset ({df_raw.shape[0]:,} rows)")
    elif upload_warning:
        st.error(f"⚠️ Upload rejected: {upload_warning}")
        st.info("Falling back to the bundled sample dataset below.")

    if encode_error:
        st.error(f"⚠️ {encode_error}")

    if df_raw is not None and df_encoded is not None:
        st.success(f"Dataset ready ({df_raw.shape[0]:,} rows)")
    elif df_raw is None:
        st.error("Dataset not found")

    if model is not None:
        if model_auto_trained:
            st.success("🤖 Model auto-trained on this dataset (RandomForestRegressor)")
            st.caption("No `.pkl` model file was found, so a fresh model was trained "
                       "on the active dataset for performance & predictions.")
        else:
            st.success(f"Model loaded: `{os.path.basename(model_path)}`")
            st.caption(f"Type: {type(model).__name__}")
    else:
        st.error("Model not found")
        if model_load_error:
            st.caption(model_load_error)

    if scaler is not None:
        st.info(f"Scaler detected: `{os.path.basename(scaler_path)}`")
    else:
        st.caption("No scaler.pkl found — using raw feature values (typical for tree-based models).")

    st.markdown("---")

    # Global filters (applied to Visualizations & Business Insights tabs)
    st.markdown("#### 🔎 Global Filters")
    if df_raw is not None:
        region_filter = st.multiselect(
            "Region", options=sorted(df_raw["region"].unique()),
            default=sorted(df_raw["region"].unique()),
        )
        smoker_filter = st.multiselect(
            "Smoker", options=sorted(df_raw["smoker"].unique()),
            default=sorted(df_raw["smoker"].unique()),
        )
        age_min, age_max = int(df_raw["age"].min()), int(df_raw["age"].max())
        age_range = st.slider("Age Range", age_min, age_max, (age_min, age_max))
    else:
        region_filter, smoker_filter, age_range = [], [], (0, 100)

    st.markdown("---")
    st.caption(f"📅 Session date: {datetime.now().strftime('%B %d, %Y')}")
    st.caption("Built with ❤️ using Streamlit, Plotly & scikit-learn")


# Apply global filters for the analytics sections
if df_raw is not None:
    filtered_df = df_raw[
        df_raw["region"].isin(region_filter)
        & df_raw["smoker"].isin(smoker_filter)
        & df_raw["age"].between(age_range[0], age_range[1])
    ].copy()
    if filtered_df.empty:
        filtered_df = df_raw.copy()
else:
    filtered_df = None


# ========================================================================================
# 10. HERO HEADER + TOP-LEVEL KPI ROW
# ========================================================================================
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">🏥 Insurance Cost Prediction System</div>
        <div class="hero-subtitle">AI-Powered Healthcare Insurance Analytics Dashboard</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi_card("📋", "Total Records", f"{df_raw.shape[0]:,}" if df_raw is not None else "—")
with k2:
    kpi_card("🧬", "Total Features", f"{len(MODEL_FEATURES)}")
with k3:
    kpi_card("🤖", "Model Status", "Active ✅" if model is not None else "Missing ❌")
with k4:
    kpi_card(
        "🔮", "Prediction Status",
        "Completed ✅" if st.session_state.prediction_made else "Awaiting Input ⏳",
    )

if using_uploaded_data:
    st.markdown(
        f'<div class="insight-box">📤 <b>Custom dataset active</b> — analytics, charts, accuracy '
        f'metrics and predictions below are now computed from your uploaded file '
        f'(<b>{uploaded_file.name}</b>, {df_raw.shape[0]:,} rows).</div>',
        unsafe_allow_html=True,
    )
elif upload_warning:
    st.markdown(
        f'<div class="insight-box">⚠️ <b>Uploaded CSV not used</b> — {upload_warning} '
        f'Showing the bundled sample dataset instead.</div>',
        unsafe_allow_html=True,
    )

st.write("")

# ========================================================================================
# UPLOAD GATE — Block everything until a CSV is uploaded
# ========================================================================================
if df_raw is None:
    st.markdown(
        """
        <div class="glass-card" style="text-align:center; padding: 3rem 2rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">📂</div>
            <div style="font-size:1.8rem; font-weight:800; font-family:'Poppins',sans-serif;
                        margin-bottom:0.6rem;">
                No Dataset Uploaded
            </div>
            <div style="font-size:1.05rem; opacity:0.75; max-width:520px; margin:0 auto 1.4rem auto;">
                Please upload your <b>insurance CSV</b> from the <b>sidebar on the left</b> to
                unlock the full analytics dashboard — charts, model performance, and predictions
                will all appear once your data is loaded.
            </div>
            <div style="font-size:0.9rem; opacity:0.55;">
                Required columns:&nbsp;
                <code>age, sex, bmi, children, smoker, region, charges</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(
            '<div class="kpi-card" style="text-align:center;">'
            '<div class="kpi-icon">1\ufe0f\u20e3</div>'
            '<div class="kpi-value" style="font-size:1rem;">Open Sidebar</div>'
            '<div class="kpi-label">Click the arrow or sidebar icon on the top-left</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            '<div class="kpi-card" style="text-align:center;">'
            '<div class="kpi-icon">2\ufe0f\u20e3</div>'
            '<div class="kpi-value" style="font-size:1rem;">Upload CSV</div>'
            '<div class="kpi-label">Drag & drop or click Browse under Upload Your Dataset</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_c:
        st.markdown(
            '<div class="kpi-card" style="text-align:center;">'
            '<div class="kpi-icon">3\ufe0f\u20e3</div>'
            '<div class="kpi-value" style="font-size:1rem;">Explore Dashboard</div>'
            '<div class="kpi-label">All tabs unlock instantly once your data is validated</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.stop()  # Nothing below runs until a file is uploaded

# ========================================================================================
# 11. MAIN TABS
# ========================================================================================
tab_names = [
    "🏠 Dashboard",
    "📁 Dataset Analytics",
    "📊 Visualizations",
    "💡 Business Insights",
    "🔬 Advanced Analytics",
    "🎯 Model Performance",
    "🔮 Prediction Center",
    "📄 Reports",
]
tabs = st.tabs(tab_names)


# ========================================================================================
# TAB 1 — DASHBOARD
# ========================================================================================
with tabs[0]:
    if df_raw is None:
        st.error("⚠️ Dataset could not be loaded. Please check the file path.")
    else:
        st.markdown('<div class="section-title">📌 Dashboard Overview</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("💰", "Average Charges", fmt_currency(df_raw["charges"].mean()))
            kpi_card("📈", "Maximum Charges", fmt_currency(df_raw["charges"].max()))
        with c2:
            kpi_card("📉", "Minimum Charges", fmt_currency(df_raw["charges"].min()))
            kpi_card("⚖️", "Average BMI", f"{df_raw['bmi'].mean():.2f}")
        with c3:
            kpi_card("🎂", "Average Age", f"{df_raw['age'].mean():.1f} yrs")
            smoker_pct = (df_raw["smoker"] == "yes").mean() * 100
            kpi_card("🚬", "Smoker Percentage", f"{smoker_pct:.1f}%")

        st.write("")
        st.markdown('<div class="section-title">⚡ Quick Snapshot</div>', unsafe_allow_html=True)

        cc1, cc2 = st.columns(2)
        with cc1:
            fig = px.histogram(
                df_raw, x="charges", nbins=40, color_discrete_sequence=[PRIMARY_COLOR],
                title="Distribution of Insurance Charges",
            )
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with cc2:
            avg_by_region = df_raw.groupby("region", as_index=False)["charges"].mean()
            fig = px.bar(
                avg_by_region, x="region", y="charges", color="region",
                color_discrete_sequence=COLOR_SEQUENCE,
                title="Average Charges by Region",
            )
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        st.markdown(
            f"""
            <div class="insight-box">
                💡 <b>Quick takeaway:</b> The dataset contains <b>{df_raw.shape[0]:,}</b> policyholder
                records across <b>{df_raw['region'].nunique()}</b> regions. Smokers represent
                <b>{smoker_pct:.1f}%</b> of the population, and on average their charges are
                <b>{fmt_currency(df_raw[df_raw['smoker']=='yes']['charges'].mean())}</b> versus
                <b>{fmt_currency(df_raw[df_raw['smoker']=='no']['charges'].mean())}</b> for non-smokers —
                a difference of roughly
                <b>{(df_raw[df_raw['smoker']=='yes']['charges'].mean() / df_raw[df_raw['smoker']=='no']['charges'].mean() - 1) * 100:.0f}%</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ========================================================================================
# TAB 2 — DATASET ANALYTICS
# ========================================================================================
with tabs[1]:
    if df_raw is None:
        st.error("⚠️ Dataset could not be loaded.")
    else:
        st.markdown('<div class="section-title">🗂️ Dataset Overview</div>', unsafe_allow_html=True)

        summary = get_eda_summary(df_raw)
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            kpi_card("📐", "Shape", f"{summary['shape'][0]} × {summary['shape'][1]}")
        with o2:
            kpi_card("🧬", "Features", f"{summary['n_features']}")
        with o3:
            kpi_card("❓", "Missing Values", f"{summary['missing']}")
        with o4:
            kpi_card("📑", "Duplicate Rows", f"{summary['duplicates']}")

        with st.expander("🔍 View Data Types", expanded=False):
            dtype_df = summary["dtypes"].reset_index()
            dtype_df.columns = ["Column", "Data Type"]
            st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.write("")
        st.markdown('<div class="section-title">📋 Interactive Dataset Viewer</div>', unsafe_allow_html=True)

        search_term = st.text_input("🔎 Search across all columns", placeholder="e.g. southeast, yes, 32...")

        view_df = df_raw.copy()
        if search_term:
            mask = view_df.astype(str).apply(
                lambda col: col.str.contains(search_term, case=False, na=False)
            ).any(axis=1)
            view_df = view_df[mask]

        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            f_region = st.multiselect("Filter by Region", sorted(df_raw["region"].unique()), key="ds_region")
        with fcol2:
            f_smoker = st.multiselect("Filter by Smoker", sorted(df_raw["smoker"].unique()), key="ds_smoker")
        with fcol3:
            f_sex = st.multiselect("Filter by Sex", sorted(df_raw["sex"].unique()), key="ds_sex")

        if f_region:
            view_df = view_df[view_df["region"].isin(f_region)]
        if f_smoker:
            view_df = view_df[view_df["smoker"].isin(f_smoker)]
        if f_sex:
            view_df = view_df[view_df["sex"].isin(f_sex)]

        st.dataframe(view_df, use_container_width=True, height=380)
        st.caption(f"Showing **{len(view_df):,}** of **{len(df_raw):,}** records.")

        csv_bytes = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Data as CSV", data=csv_bytes,
            file_name="insurance_filtered.csv", mime="text/csv",
        )


# ========================================================================================
# TAB 3 — VISUALIZATIONS
# ========================================================================================
with tabs[2]:
    if filtered_df is None or filtered_df.empty:
        st.error("⚠️ No data available for visualization.")
    else:
        df_v = filtered_df
        st.markdown('<div class="section-title">📊 Univariate Distributions</div>', unsafe_allow_html=True)

        # 1, 2, 3, 4 — Age / BMI / Charges / Children distributions
        v1, v2 = st.columns(2)
        with v1:
            fig = px.histogram(df_v, x="age", nbins=30, color_discrete_sequence=[PRIMARY_COLOR],
                                marginal="box", title="1. Age Distribution")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with v2:
            fig = px.histogram(df_v, x="bmi", nbins=30, color_discrete_sequence=[SECONDARY_COLOR],
                                marginal="box", title="2. BMI Distribution")
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        v3, v4 = st.columns(2)
        with v3:
            fig = px.histogram(df_v, x="charges", nbins=35, color_discrete_sequence=[ACCENT_COLOR],
                                marginal="box", title="3. Charges Distribution")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with v4:
            children_counts = df_v["children"].value_counts().sort_index().reset_index()
            children_counts.columns = ["children", "count"]
            fig = px.bar(children_counts, x="children", y="count",
                          color="children", color_continuous_scale="Viridis",
                          title="4. Children Distribution")
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        st.markdown('<div class="section-title">🧮 Categorical Counts</div>', unsafe_allow_html=True)
        v5, v6, v7 = st.columns(3)
        with v5:
            fig = px.pie(df_v, names="sex", title="5. Gender Count Plot", hole=0.45,
                         color_discrete_sequence=COLOR_SEQUENCE)
            st.plotly_chart(styled_plot(fig, height=360), use_container_width=True)
        with v6:
            fig = px.pie(df_v, names="smoker", title="6. Smoker Count Plot", hole=0.45,
                         color_discrete_sequence=[SUCCESS_COLOR, DANGER_COLOR])
            st.plotly_chart(styled_plot(fig, height=360), use_container_width=True)
        with v7:
            region_counts = df_v["region"].value_counts().reset_index()
            region_counts.columns = ["region", "count"]
            fig = px.bar(region_counts, x="region", y="count", color="region",
                          color_discrete_sequence=COLOR_SEQUENCE, title="7. Region Distribution")
            st.plotly_chart(styled_plot(fig, height=360), use_container_width=True)

        st.markdown('<div class="section-title">📐 Distribution Shape & Outliers</div>', unsafe_allow_html=True)
        v8, v9 = st.columns(2)
        with v8:
            # 8. Histogram with KDE
            hist_data = [df_v["charges"].values]
            fig = ff.create_distplot(hist_data, group_labels=["Charges"], colors=[PRIMARY_COLOR],
                                      show_rug=False)
            fig.update_layout(title="8. Histogram with KDE — Charges")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with v9:
            # 9. Boxplots for outlier detection
            fig = make_subplots(rows=1, cols=3, subplot_titles=("Age", "BMI", "Charges"))
            fig.add_trace(go.Box(y=df_v["age"], name="Age", marker_color=PRIMARY_COLOR), row=1, col=1)
            fig.add_trace(go.Box(y=df_v["bmi"], name="BMI", marker_color=SECONDARY_COLOR), row=1, col=2)
            fig.add_trace(go.Box(y=df_v["charges"], name="Charges", marker_color=ACCENT_COLOR), row=1, col=3)
            fig.update_layout(title="9. Boxplots for Outlier Detection", showlegend=False)
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        # 10. Violin plots
        st.markdown('<div class="section-title">🎻 Distribution Comparisons</div>', unsafe_allow_html=True)
        v10, v11 = st.columns(2)
        with v10:
            fig = px.violin(df_v, x="smoker", y="charges", color="smoker", box=True, points="outliers",
                             color_discrete_sequence=[SUCCESS_COLOR, DANGER_COLOR],
                             title="10. Violin Plot — Charges by Smoker")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with v11:
            fig = px.violin(df_v, x="region", y="charges", color="region", box=True, points=False,
                             color_discrete_sequence=COLOR_SEQUENCE,
                             title="10. Violin Plot — Charges by Region")
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        # 11. Pair plot alternative
        st.markdown('<div class="section-title">🔗 Relationship Exploration</div>', unsafe_allow_html=True)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Age vs Charges", "BMI vs Charges"))
        for smoker_val, color in zip(["no", "yes"], [SUCCESS_COLOR, DANGER_COLOR]):
            sub = df_v[df_v["smoker"] == smoker_val]
            fig.add_trace(go.Scatter(x=sub["age"], y=sub["charges"], mode="markers",
                                      name=f"Smoker: {smoker_val}", marker=dict(color=color, opacity=0.6),
                                      legendgroup=smoker_val), row=1, col=1)
            fig.add_trace(go.Scatter(x=sub["bmi"], y=sub["charges"], mode="markers",
                                      name=f"Smoker: {smoker_val}", marker=dict(color=color, opacity=0.6),
                                      legendgroup=smoker_val, showlegend=False), row=1, col=2)
        fig.update_layout(title="11. Pair Plot Alternative — Age & BMI vs Charges (by Smoker)")
        st.plotly_chart(styled_plot(fig), use_container_width=True)

        # 12. Correlation Heatmap
        v12, v13 = st.columns(2)
        with v12:
            corr = encode_dataset(df_v).corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto",
                             title="12. Correlation Heatmap")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with v13:
            # 13. Scatter matrix
            fig = px.scatter_matrix(
                df_v, dimensions=["age", "bmi", "children", "charges"], color="smoker",
                color_discrete_sequence=[SUCCESS_COLOR, DANGER_COLOR], title="13. Scatter Matrix",
            )
            fig.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=4, opacity=0.6))
            st.plotly_chart(styled_plot(fig, height=480), use_container_width=True)


# ========================================================================================
# TAB 4 — BUSINESS INSIGHTS
# ========================================================================================
with tabs[3]:
    if filtered_df is None or filtered_df.empty:
        st.error("⚠️ No data available for business insights.")
    else:
        df_b = filtered_df
        st.markdown('<div class="section-title">💡 Key Business Relationships</div>', unsafe_allow_html=True)

        b1, b2 = st.columns(2)
        with b1:
            fig = safe_scatter_with_trend(df_b, "age", "charges", "smoker",
                                           ["bmi", "region", "children"], "Age vs Charges",
                                           [SUCCESS_COLOR, DANGER_COLOR])
            st.plotly_chart(styled_plot(fig), use_container_width=True)
            st.markdown(
                '<div class="insight-box">📈 Charges generally trend upward with age, and the '
                'gap between smokers and non-smokers widens considerably for older policyholders.</div>',
                unsafe_allow_html=True,
            )
        with b2:
            fig = safe_scatter_with_trend(df_b, "bmi", "charges", "smoker",
                                           ["age", "region", "children"], "BMI vs Charges",
                                           [SUCCESS_COLOR, DANGER_COLOR])
            st.plotly_chart(styled_plot(fig), use_container_width=True)
            st.markdown(
                '<div class="insight-box">⚖️ High BMI combined with smoking is associated with '
                'a sharp escalation in charges — a clear high-risk combination for underwriting.</div>',
                unsafe_allow_html=True,
            )

        b3, b4 = st.columns(2)
        with b3:
            fig = px.box(df_b, x="children", y="charges", color="children",
                         color_discrete_sequence=COLOR_SEQUENCE, title="Children vs Charges")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
            st.markdown(
                '<div class="insight-box">👶 The number of dependents has only a mild effect '
                'on charges compared to smoking status and age.</div>',
                unsafe_allow_html=True,
            )
        with b4:
            fig = px.box(df_b, x="smoker", y="charges", color="smoker",
                         color_discrete_sequence=[SUCCESS_COLOR, DANGER_COLOR], title="Smoking vs Charges")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
            smoker_avg = df_b[df_b["smoker"] == "yes"]["charges"].mean()
            nonsmoker_avg = df_b[df_b["smoker"] == "no"]["charges"].mean()
            st.markdown(
                f'<div class="insight-box">🚬 <b>Smoking increases insurance charges significantly</b> — '
                f'smokers pay an average of {fmt_currency(smoker_avg)} compared to '
                f'{fmt_currency(nonsmoker_avg)} for non-smokers '
                f'(≈{(smoker_avg/nonsmoker_avg - 1)*100:.0f}% higher).</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title">🌍 Regional Patterns</div>', unsafe_allow_html=True)
        fig = px.box(df_b, x="region", y="charges", color="region",
                      color_discrete_sequence=COLOR_SEQUENCE, title="Region vs Charges")
        st.plotly_chart(styled_plot(fig), use_container_width=True)
        region_means = df_b.groupby("region")["charges"].mean().sort_values(ascending=False)
        st.markdown(
            f'<div class="insight-box">🌍 <b>{region_means.index[0].title()}</b> has the highest '
            f'average charges ({fmt_currency(region_means.iloc[0])}), while '
            f'<b>{region_means.index[-1].title()}</b> has the lowest '
            f'({fmt_currency(region_means.iloc[-1])}). Regional variation is modest compared to '
            f'the effect of smoking status.</div>',
            unsafe_allow_html=True,
        )


# ========================================================================================
# TAB 5 — ADVANCED ANALYTICS
# ========================================================================================
with tabs[4]:
    if df_encoded is None:
        st.error("⚠️ Dataset could not be loaded.")
    else:
        st.markdown('<div class="section-title">🔬 Correlation Matrix</div>', unsafe_allow_html=True)
        corr_full = df_encoded.corr()
        fig = px.imshow(corr_full, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto",
                         title="Full Feature Correlation Matrix (Encoded Features)")
        st.plotly_chart(styled_plot(fig, height=520), use_container_width=True)

        a1, a2 = st.columns(2)
        with a1:
            st.markdown('<div class="section-title">🌟 Feature Importance</div>', unsafe_allow_html=True)
            if model is not None:
                imp_df = get_feature_importance(model)
                if not imp_df.empty:
                    fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                                  color="Importance", color_continuous_scale="Plasma",
                                  title="Model Feature Importance")
                    fig.update_layout(yaxis=dict(categoryorder="total ascending"))
                    st.plotly_chart(styled_plot(fig), use_container_width=True)
                else:
                    st.info("The loaded model does not expose `feature_importances_`.")
            else:
                st.warning("Model not loaded — feature importance unavailable.")

        with a2:
            st.markdown('<div class="section-title">🧮 Mutual Information Scores</div>', unsafe_allow_html=True)
            mi_df = compute_mutual_info(df_encoded)
            fig = px.bar(mi_df, x="Mutual Information", y="Feature", orientation="h",
                          color="Mutual Information", color_continuous_scale="Teal",
                          title="Mutual Information with Charges")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        st.markdown('<div class="section-title">🏆 Feature Ranking</div>', unsafe_allow_html=True)
        if model is not None and hasattr(model, "feature_importances_"):
            rank_df = get_feature_importance(model).reset_index(drop=True)
            rank_df.index += 1
            rank_df = rank_df.rename_axis("Rank").reset_index()
            rank_df["Importance"] = rank_df["Importance"].map(lambda x: f"{x:.4f}")
            st.dataframe(rank_df, use_container_width=True, hide_index=True)
        else:
            mi_rank = mi_df.reset_index(drop=True)
            mi_rank.index += 1
            mi_rank = mi_rank.rename_axis("Rank").reset_index()
            st.dataframe(mi_rank, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-title">📋 Statistical Summary</div>', unsafe_allow_html=True)
        desc_df = df_encoded.describe().T.round(4)
        try:
            st.dataframe(
                desc_df.style.background_gradient(cmap="Purples", axis=0),
                use_container_width=True,
            )
        except Exception:
            st.dataframe(desc_df, use_container_width=True)


# ========================================================================================
# TAB 6 — MODEL PERFORMANCE
# ========================================================================================
with tabs[5]:
    if model is None or df_encoded is None:
        st.error("⚠️ Model and/or dataset not available — cannot compute performance metrics.")
    else:
        with st.spinner("⏳ Evaluating model on a hold-out test split..."):
            metrics, X_train, X_test, y_train, y_test, y_pred = evaluate_model(model, df_encoded)

        st.markdown('<div class="section-title">🎯 Machine Learning Performance</div>', unsafe_allow_html=True)
        st.caption(
            "Metrics computed on an 80/20 hold-out split (random_state=42) of the provided dataset, "
            "since the original training split is not bundled with the pickled model."
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            kpi_card("📈", "R² Score", f"{metrics['R2 Score']:.4f}")
        with m2:
            kpi_card("📏", "MAE", fmt_currency(metrics["MAE"]))
        with m3:
            kpi_card("📐", "MSE", f"{metrics['MSE']:,.0f}")
        with m4:
            kpi_card("📊", "RMSE", fmt_currency(metrics["RMSE"]))
        with m5:
            kpi_card("📉", "MAPE", f"{metrics['MAPE']:.2f}%")

        st.write("")
        st.markdown('<div class="section-title">🏆 Executive Model Performance Dashboard</div>', unsafe_allow_html=True)
        st.caption(
            "A single high-level view of accuracy, fit quality, error spread, and the strongest "
            "predictors — ideal for sharing with stakeholders."
        )
        imp_df_exec = get_feature_importance(model)
        try:
            exec_fig = build_executive_dashboard(metrics, y_test, y_pred, imp_df_exec)
            st.plotly_chart(styled_plot(exec_fig, height=700), use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"⚠️ Executive dashboard could not be rendered: {exc}")

        st.write("")
        st.markdown('<div class="section-title">📈 Model Evaluation Plots</div>', unsafe_allow_html=True)

        residuals = y_test.values - y_pred
        pct_error = (residuals / y_test.values) * 100

        e1, e2 = st.columns(2)
        with e1:
            fig = px.scatter(x=y_test, y=y_pred, opacity=0.6, color_discrete_sequence=[PRIMARY_COLOR],
                              labels={"x": "Actual Charges", "y": "Predicted Charges"},
                              title="1. Actual vs Predicted")
            min_v, max_v = float(y_test.min()), float(y_test.max())
            fig.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines",
                                      line=dict(color=DANGER_COLOR, dash="dash"), name="Perfect Prediction"))
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with e2:
            fig = px.scatter(x=y_pred, y=residuals, opacity=0.6, color_discrete_sequence=[SECONDARY_COLOR],
                              labels={"x": "Predicted Charges", "y": "Residual"},
                              title="2. Residual Plot")
            fig.add_hline(y=0, line_dash="dash", line_color=DANGER_COLOR)
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        e3, e4 = st.columns(2)
        with e3:
            fig = px.histogram(x=pct_error, nbins=30, color_discrete_sequence=[ACCENT_COLOR],
                                labels={"x": "Percentage Error (%)"}, title="3. Error Distribution")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with e4:
            fig = px.scatter(x=y_test, y=residuals, opacity=0.6, color_discrete_sequence=[PRIMARY_COLOR],
                              labels={"x": "Actual Charges", "y": "Prediction Error"},
                              title="4. Prediction Error Plot")
            fig.add_hline(y=0, line_dash="dash", line_color=DANGER_COLOR)
            st.plotly_chart(styled_plot(fig), use_container_width=True)

        e5, e6 = st.columns(2)
        with e5:
            with st.spinner("⏳ Computing learning curve (re-trains the model on multiple subsets)..."):
                train_sizes, train_scores, test_scores = compute_learning_curve(model, df_encoded)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=train_sizes, y=train_scores.mean(axis=1), mode="lines+markers",
                                      name="Training Score", line=dict(color=PRIMARY_COLOR)))
            fig.add_trace(go.Scatter(x=train_sizes, y=test_scores.mean(axis=1), mode="lines+markers",
                                      name="Validation Score", line=dict(color=SECONDARY_COLOR)))
            fig.update_layout(title="5. Learning Curve", xaxis_title="Training Set Size", yaxis_title="R² Score")
            st.plotly_chart(styled_plot(fig), use_container_width=True)
        with e6:
            with st.spinner("⏳ Computing validation curve..."):
                param_name, param_range, vc_train, vc_test = compute_validation_curve(model, df_encoded)
            if param_name is not None:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=param_range, y=vc_train.mean(axis=1), mode="lines+markers",
                                          name="Training Score", line=dict(color=PRIMARY_COLOR)))
                fig.add_trace(go.Scatter(x=param_range, y=vc_test.mean(axis=1), mode="lines+markers",
                                          name="Validation Score", line=dict(color=SECONDARY_COLOR)))
                fig.update_layout(title=f"6. Validation Curve ({param_name})", xaxis_title=param_name,
                                   yaxis_title="R² Score")
                st.plotly_chart(styled_plot(fig), use_container_width=True)
            else:
                st.info("Validation curve unavailable — the model does not expose a tunable "
                        "`n_estimators` or `max_depth` parameter.")

        e7, e8 = st.columns(2)
        with e7:
            imp_df = get_feature_importance(model)
            if not imp_df.empty:
                fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                              color="Importance", color_continuous_scale="Plasma",
                              title="7. Feature Importance Plot")
                fig.update_layout(yaxis=dict(categoryorder="total ascending"))
                st.plotly_chart(styled_plot(fig), use_container_width=True)
            else:
                st.info("Feature importance unavailable for this model type.")
        with e8:
            fig = ff.create_distplot([residuals], group_labels=["Residuals"], colors=[DANGER_COLOR],
                                      show_rug=False)
            fig.update_layout(title="8. Residual Histogram")
            st.plotly_chart(styled_plot(fig), use_container_width=True)


# ========================================================================================
# TAB 7 — PREDICTION CENTER
# ========================================================================================
with tabs[6]:
    if model is None or df_raw is None:
        st.error("⚠️ Model and/or dataset not available — prediction center disabled.")
    else:
        st.markdown('<div class="section-title">🔮 Predict Insurance Charges</div>', unsafe_allow_html=True)
        st.caption("Fill in the policyholder details below and click **PREDICT INSURANCE CHARGES**.")

        with st.form("prediction_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                age = st.slider("🎂 Age", min_value=18, max_value=64, value=30, help="Age of the policyholder")
                bmi = st.number_input("⚖️ BMI", min_value=10.0, max_value=55.0, value=25.0, step=0.1,
                                       help="Body Mass Index")
            with p2:
                sex = st.selectbox("🧑 Sex", options=["male", "female"], help="Biological sex of the policyholder")
                children = st.slider("👶 Number of Children", min_value=0, max_value=5, value=0,
                                      help="Number of dependents covered by the insurance")
            with p3:
                smoker = st.selectbox("🚬 Smoker", options=["no", "yes"], help="Whether the policyholder smokes")
                region = st.selectbox("🌍 Region", options=REGION_COLUMNS, format_func=lambda r: r.title(),
                                       help="Residential region of the policyholder")

            submitted = st.form_submit_button("🚀 PREDICT INSURANCE CHARGES", use_container_width=True)

        if submitted:
            progress = st.progress(0, text="Preparing input features...")
            X_input = encode_single_input(age, sex, bmi, children, smoker, region)
            progress.progress(35, text="Applying preprocessing...")
            X_input_scaled = apply_scaler_if_available(X_input, scaler)
            progress.progress(70, text="Running model inference...")

            try:
                prediction = float(model.predict(X_input_scaled)[0])
                progress.progress(100, text="Done!")
                progress.empty()

                st.session_state.prediction_made = True
                st.session_state.last_prediction = prediction
                st.session_state.last_inputs = {
                    "Age": age, "Sex": sex, "BMI": bmi, "Children": children,
                    "Smoker": smoker, "Region": region,
                }

                st.success("✅ Prediction completed successfully!")

                r1, r2, r3 = st.columns([1.3, 1, 1])
                with r1:
                    st.markdown(
                        f"""
                        <div class="glass-card">
                            <div class="kpi-label">Predicted Insurance Charges</div>
                            <div class="prediction-amount">{fmt_currency(prediction)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with r2:
                    std, conf_score = confidence_from_forest(model, X_input_scaled, prediction)
                    if conf_score is not None:
                        st.markdown(
                            f"""
                            <div class="glass-card">
                                <div class="kpi-label">Confidence Indicator</div>
                                <div class="kpi-value">{conf_score:.1f}%</div>
                                <div class="kpi-delta" style="color:#94A3B8;">
                                    ±{fmt_currency(std)} (tree ensemble std. dev.)
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.progress(min(1.0, conf_score / 100))
                    else:
                        st.markdown(
                            """
                            <div class="glass-card">
                                <div class="kpi-label">Confidence Indicator</div>
                                <div class="kpi-value">N/A</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with r3:
                    risk = risk_category(prediction, df_raw)
                    risk_class = {"Low Risk": "risk-low", "Medium Risk": "risk-medium", "High Risk": "risk-high"}[risk]
                    risk_icon = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}[risk]
                    st.markdown(
                        f"""
                        <div class="glass-card">
                            <div class="kpi-label">Risk Category</div>
                            <div style="margin-top:8px;">
                                <span class="risk-badge {risk_class}">{risk_icon} {risk}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # ---------------- Prediction Explanation ----------------
                st.write("")
                st.markdown('<div class="section-title">🧠 Prediction Explanation</div>', unsafe_allow_html=True)

                imp_df = get_feature_importance(model)
                if not imp_df.empty:
                    # SHAP-style approximation: importance * standardized deviation from dataset mean
                    means = df_encoded[MODEL_FEATURES].mean()
                    stds = df_encoded[MODEL_FEATURES].std().replace(0, 1)
                    deviations = (X_input.iloc[0] - means) / stds
                    contrib = imp_df.set_index("Feature")["Importance"] * deviations[MODEL_FEATURES]
                    contrib_df = contrib.reset_index()
                    contrib_df.columns = ["Feature", "Estimated Impact"]
                    contrib_df = contrib_df.sort_values("Estimated Impact", key=abs, ascending=False)

                    expl1, expl2 = st.columns([1.2, 1])
                    with expl1:
                        fig = px.bar(
                            contrib_df, x="Estimated Impact", y="Feature", orientation="h",
                            color="Estimated Impact", color_continuous_scale="RdBu",
                            title="SHAP-Style Local Feature Impact (Approximate)",
                        )
                        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
                        st.plotly_chart(styled_plot(fig, height=380), use_container_width=True)
                    with expl2:
                        top_feature = contrib_df.iloc[0]["Feature"]
                        st.markdown("**Top influencing features for this prediction:**")
                        st.dataframe(contrib_df.head(5), use_container_width=True, hide_index=True)

                        st.markdown('<div class="section-title" style="font-size:1.1rem;">📌 Business Interpretation</div>',
                                     unsafe_allow_html=True)
                        interpretations = []
                        if smoker == "yes":
                            interpretations.append("🚬 **Smoking increases insurance charges significantly** — "
                                                     "this is consistently the strongest cost driver in the model.")
                        if bmi >= 30:
                            interpretations.append("⚖️ A BMI in the obese range (≥30) tends to raise predicted charges, "
                                                     "especially when combined with smoking.")
                        if age >= 50:
                            interpretations.append("🎂 Higher age is associated with higher medical costs and "
                                                     "therefore higher predicted charges.")
                        if children >= 3:
                            interpretations.append("👶 A larger number of dependents has a modest upward "
                                                     "effect on charges.")
                        if not interpretations:
                            interpretations.append("✅ This profile reflects relatively low-risk characteristics "
                                                     "(non-smoker, moderate BMI/age), resulting in a lower predicted charge.")
                        for line in interpretations:
                            st.markdown(f'<div class="insight-box">{line}</div>', unsafe_allow_html=True)
                else:
                    st.info("Feature importance is unavailable for this model type — "
                            "showing business interpretation only.")

            except Exception as exc:  # noqa: BLE001
                st.error(f"❌ Prediction failed: {exc}")

        elif st.session_state.prediction_made and st.session_state.last_prediction is not None:
            st.info("ℹ️ Showing your most recent prediction below. Submit the form again to update it.")
            prediction = st.session_state.last_prediction
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="kpi-label">Last Predicted Insurance Charges</div>
                    <div class="prediction-amount">{fmt_currency(prediction)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ========================================================================================
# TAB 8 — REPORTS
# ========================================================================================
with tabs[7]:
    st.markdown('<div class="section-title">📄 Export Center</div>', unsafe_allow_html=True)

    rc1, rc2, rc3 = st.columns(3)

    # ---- Prediction Report ----
    with rc1:
        st.markdown("#### 🔮 Prediction Report")
        if st.session_state.prediction_made and st.session_state.last_inputs is not None:
            inputs = st.session_state.last_inputs
            prediction = st.session_state.last_prediction
            risk = risk_category(prediction, df_raw) if df_raw is not None else "N/A"
            report_text = (
                "INSURANCE CHARGE PREDICTION REPORT\n"
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                "------------------------------------------\n"
                f"Age:               {inputs['Age']}\n"
                f"Sex:               {inputs['Sex']}\n"
                f"BMI:               {inputs['BMI']}\n"
                f"Children:          {inputs['Children']}\n"
                f"Smoker:            {inputs['Smoker']}\n"
                f"Region:            {inputs['Region']}\n"
                "------------------------------------------\n"
                f"Predicted Charges: {fmt_currency(prediction)}\n"
                f"Risk Category:     {risk}\n"
            )
            st.download_button("⬇️ Download Prediction Report (.txt)", data=report_text,
                                file_name="prediction_report.txt", mime="text/plain")
            st.text(report_text)
        else:
            st.info("Make a prediction in the **Prediction Center** tab to enable this report.")

    # ---- Dataset CSV ----
    with rc2:
        st.markdown("#### 📁 Dataset Export")
        if df_raw is not None:
            st.download_button("⬇️ Download Full Dataset (.csv)", data=df_raw.to_csv(index=False).encode("utf-8"),
                                file_name="insurance_dataset.csv", mime="text/csv")
            st.caption(f"{df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
        else:
            st.info("Dataset not available.")

    # ---- Analytics Report ----
    with rc3:
        st.markdown("#### 📊 Analytics Report")
        if df_raw is not None:
            smoker_pct = (df_raw["smoker"] == "yes").mean() * 100
            lines = [
                "INSURANCE DATASET — ANALYTICS REPORT",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "------------------------------------------",
                f"Total Records:        {df_raw.shape[0]}",
                f"Total Features:       {df_raw.shape[1] - 1}",
                f"Missing Values:       {df_raw.isnull().sum().sum()}",
                f"Duplicate Rows:       {df_raw.duplicated().sum()}",
                "------------------------------------------",
                f"Average Charges:      {fmt_currency(df_raw['charges'].mean())}",
                f"Median Charges:       {fmt_currency(df_raw['charges'].median())}",
                f"Max Charges:          {fmt_currency(df_raw['charges'].max())}",
                f"Min Charges:          {fmt_currency(df_raw['charges'].min())}",
                f"Average Age:          {df_raw['age'].mean():.1f}",
                f"Average BMI:          {df_raw['bmi'].mean():.2f}",
                f"Smoker Percentage:    {smoker_pct:.1f}%",
            ]
            if model is not None and df_encoded is not None:
                try:
                    m, *_ = evaluate_model(model, df_encoded)
                    lines += [
                        "------------------------------------------",
                        "MODEL PERFORMANCE (hold-out test split)",
                        f"R2 Score:  {m['R2 Score']:.4f}",
                        f"MAE:       {fmt_currency(m['MAE'])}",
                        f"RMSE:      {fmt_currency(m['RMSE'])}",
                        f"MAPE:      {m['MAPE']:.2f}%",
                    ]
                except Exception:
                    pass
            analytics_report = "\n".join(lines)
            st.download_button("⬇️ Download Analytics Report (.txt)", data=analytics_report,
                                file_name="analytics_report.txt", mime="text/plain")
            st.text(analytics_report)
        else:
            st.info("Dataset not available.")

# ========================================================================================
# FOOTER
# ========================================================================================
st.markdown(
    """
    <div class="app-footer">
        🏥 Insurance Cost Prediction System &nbsp;|&nbsp; Powered by Streamlit, Plotly & scikit-learn
        &nbsp;|&nbsp; Built for portfolio & business demonstration purposes
    </div>
    """,
    unsafe_allow_html=True,
)
