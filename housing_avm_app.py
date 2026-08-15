"""
Project Title : Vizag Ghar Value — A Friendly Home Value Estimator
Case Study    : Real Estate Pricing & Geographic Micro-Market Clustering
Dataset       : Scikit-Learn California Housing Dataset (public reference
                dataset), re-themed with Visakhapatnam locality names so the
                demo feels locally relevant.

IMPORTANT NOTE ON THE DATA (read this before presenting the project):
    This app is an academic case study, not a live market feed. The actual
    numbers come from a well-known public housing dataset. To make the demo
    relatable, the six geographic clusters the model discovers are labelled
    with real Visakhapatnam locality names (Gajuwaka, Seethammadhara,
    Dwaraka Nagar, Madhurawada, MVP Colony, Rushikonda), ordered from more
    affordable to more premium — but the underlying prices, coordinates and
    population figures are from the reference dataset, not actual Vizag
    listings. This is disclosed on-screen in the "How this works" tab so the
    project is transparent about its scope.

Description   : Two ways to get a home value estimate — a friendly chatbot
                flow ("Ghar Bot") and a plain-language quick-estimate form —
                built so someone with zero real-estate or data-science
                background can use it. All the technical machine-learning
                detail (model comparison, accuracy metrics, clustering
                diagnostics) is tucked into a separate "For Real Estate
                Experts" tab so it doesn't get in a normal user's way.

Run with:
    pip install streamlit pandas numpy scikit-learn plotly
    streamlit run vizag_ghar_value_app.py
"""

import re
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import fetch_california_housing
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)

# ============================================================
# 1. PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Vizag Ghar Value — What's Your Home Worth?",
    page_icon="\U0001F3E1",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDIGO = "#6366F1"
VIOLET = "#8B5CF6"
CYAN = "#22D3EE"
ROSE = "#FB7185"
AMBER = "#FBBF24"
EMERALD = "#34D399"
INK = "#0F0B2E"
INK_2 = "#1E1B4B"
TEXT_ON_INK = "#EDE9FE"
MUTED_ON_INK = "#A5B4FC"

PLOTLY_TEMPLATE = "plotly_dark"
CHART_PAPER_BG = "rgba(0,0,0,0)"
CHART_PLOT_BG = "rgba(0,0,0,0)"
CATEGORY_COLORS = [INDIGO, CYAN, ROSE, AMBER, EMERALD, VIOLET]

# ============================================================
# 2. GLOBAL CSS
# ============================================================
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}
        .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }}

        .hero {{
            background: linear-gradient(120deg, {INK} 0%, {INK_2} 55%, #3B0764 100%);
            border-radius: 20px; padding: 2.4rem 2.6rem; margin-bottom: 1.6rem;
            box-shadow: 0 10px 40px rgba(99, 102, 241, 0.25);
            position: relative; overflow: hidden;
        }}
        .hero::after {{
            content: ""; position: absolute; inset: 0;
            background: radial-gradient(circle at 85% 20%, rgba(139,92,246,0.35), transparent 55%);
        }}
        .hero-badge {{
            display: inline-block; background: rgba(34, 211, 238, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.4); color: {CYAN};
            font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
            text-transform: uppercase; padding: 4px 12px; border-radius: 999px;
            margin-bottom: 14px; position: relative;
        }}
        .hero-title {{ font-size: 2.3rem; font-weight: 800; color: {TEXT_ON_INK}; margin: 0 0 8px 0; position: relative; line-height: 1.15; }}
        .hero-title span {{
            background: linear-gradient(90deg, {CYAN}, {VIOLET});
            -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
        }}
        .hero-subtitle {{ font-size: 1rem; color: {MUTED_ON_INK}; max-width: 760px; line-height: 1.55; position: relative; }}

        .metric-card {{
            background: linear-gradient(150deg, {INK_2}, #2E1065);
            border: 1px solid rgba(139, 92, 246, 0.35); border-radius: 16px;
            padding: 22px 18px; text-align: center; height: 100%;
            box-shadow: 0 4px 20px rgba(99, 102, 241, 0.18);
        }}
        .metric-card .icon {{ font-size: 1.3rem; margin-bottom: 4px; }}
        .metric-card h3 {{ margin: 0; font-size: 1.5rem; color: {TEXT_ON_INK}; font-weight: 800; }}
        .metric-card p {{ margin: 6px 0 0 0; font-size: 0.76rem; color: {MUTED_ON_INK}; letter-spacing: 0.03em; text-transform: uppercase; }}

        .area-card {{
            background: linear-gradient(150deg, {INK_2}, #2E1065);
            border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 16px;
            padding: 18px 20px; height: 100%;
        }}
        .area-card h4 {{ margin: 0 0 4px 0; color: {TEXT_ON_INK}; font-size: 1.1rem; }}
        .area-card .price {{ font-size: 1.3rem; font-weight: 800; color: {CYAN}; margin: 6px 0; }}
        .area-card p {{ margin: 0; color: {MUTED_ON_INK}; font-size: 0.85rem; line-height: 1.5; }}

        .section-note {{
            background: linear-gradient(90deg, rgba(139,92,246,0.10), rgba(34,211,238,0.06));
            border-left: 3px solid {VIOLET}; padding: 12px 16px; border-radius: 8px;
            font-size: 0.88rem; opacity: 0.92; margin-top: 10px;
        }}
        .section-note.warn {{ border-left-color: {AMBER}; }}
        .section-head {{ font-size: 1.15rem; font-weight: 700; margin: 0.3rem 0 0.6rem 0; display: flex; align-items: center; gap: 8px; }}
        .section-head .bar {{ width: 4px; height: 18px; border-radius: 3px; background: linear-gradient(180deg, {CYAN}, {VIOLET}); display: inline-block; }}

        div[data-testid="stMetricValue"] {{ color: {VIOLET}; }}
        .stTabs [data-baseweb="tab-list"] {{ gap: 6px; flex-wrap: wrap; }}
        .stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; font-weight: 600; }}
        footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. CURRENCY HELPERS
# ============================================================
USD_TO_INR = 83.0


def usd_to_inr(usd_amount) -> float:
    return usd_amount * USD_TO_INR


def format_inr(amount: float, decimals: int = 0) -> str:
    amount = round(amount, decimals)
    negative = amount < 0
    amount = abs(amount)
    whole, frac = (f"{amount:.{decimals}f}".split(".") if decimals > 0 else (str(int(amount)), ""))
    if len(whole) > 3:
        last3, rest = whole[-3:], whole[:-3]
        rest = re.sub(r"(\d)(?=(\d{2})+(?!\d))", r"\1,", rest)
        whole = f"{rest},{last3}"
    out = f"\u20B9{whole}{'.' + frac if frac else ''}"
    return f"-{out}" if negative else out


def format_inr_short(amount: float) -> str:
    if amount >= 1_00_00_000:
        return f"\u20B9{amount / 1_00_00_000:.2f} Cr"
    if amount >= 1_00_000:
        return f"\u20B9{amount / 1_00_000:.2f} L"
    return format_inr(amount)


def metric_card(icon: str, value: str, label: str) -> str:
    return f'<div class="metric-card"><div class="icon">{icon}</div><h3>{value}</h3><p>{label}</p></div>'


def section_head(text: str) -> str:
    return f'<div class="section-head"><span class="bar"></span>{text}</div>'


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor=CHART_PAPER_BG, plot_bgcolor=CHART_PLOT_BG,
        font=dict(family="Inter, sans-serif", color=TEXT_ON_INK, size=12),
        margin=dict(l=10, r=10, t=40, b=10), height=height, legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.15)", zerolinecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zerolinecolor="rgba(148,163,184,0.2)")
    return fig


# ============================================================
# 4. VIZAG AREA NAMES (mapped onto the discovered clusters)
# ============================================================
# Ordered from generally more affordable to more premium, matched to the
# cluster with the lowest median price up to the highest, once clustering
# has run. Real Vizag locality names are used for relatability only — see
# the module docstring and the "How this works" tab for the data disclosure.
VIZAG_AREAS_BY_TIER = [
    ("Gajuwaka", "An industrial, well-connected part of the city — generally the most budget-friendly."),
    ("Seethammadhara", "A settled, central residential area with a mix of older and newer homes."),
    ("Dwaraka Nagar", "The commercial heart of Vizag — central, convenient, moderately priced."),
    ("Madhurawada", "A fast-growing IT corridor with newer apartment complexes."),
    ("MVP Colony", "An established, sought-after residential neighbourhood."),
    ("Rushikonda", "Beachfront and hillside — the most premium micro-market."),
]
N_CLUSTERS = len(VIZAG_AREAS_BY_TIER)

QUESTIONS_GLOSSARY = {
    "area": "Which part of Vizag your home is in — this matters a lot for pricing.",
    "age": "How many years old the house is.",
    "rooms": "Total rooms — bedrooms, hall and kitchen combined.",
    "bedrooms": "How many of those rooms are bedrooms.",
    "family": "How many people usually live in the home.",
    "income": "A rough monthly household income, used only to gauge the general affordability level of the area — not stored or shared anywhere.",
}


# ============================================================
# 5. DATA LOADING, CLEANING & CLUSTERING
# ============================================================
@st.cache_resource(show_spinner="Setting things up for the first time...")
def load_and_process_data(n_clusters: int = N_CLUSTERS):
    housing = fetch_california_housing(as_frame=True)
    data = housing.frame
    data = data[
        (data["AveRooms"] < 20) & (data["AveBedrms"] < 5) & (data["Population"] < 10000)
    ].reset_index(drop=True)

    coords = data[["Latitude", "Longitude"]]
    coord_scaler = StandardScaler()
    coords_scaled = coord_scaler.fit_transform(coords)

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data["MicroMarket"] = kmeans.fit_predict(coords_scaled)

    cluster_medians = data.groupby("MicroMarket")["MedHouseVal"].median().to_dict()
    data["MarketMedianPrice"] = data["MicroMarket"].map(cluster_medians)
    data["RoomDensity"] = data["AveRooms"] / data["AveOccup"]
    data["BedroomRatio"] = data["AveBedrms"] / data["AveRooms"]

    # Map raw cluster ids -> Vizag area names, ordered by median price so the
    # naming (affordable -> premium) lines up with the real data pattern.
    ordered_clusters = sorted(cluster_medians, key=cluster_medians.get)
    cluster_to_area = {
        cluster_id: VIZAG_AREAS_BY_TIER[i][0] for i, cluster_id in enumerate(ordered_clusters)
    }
    data["Area"] = data["MicroMarket"].map(cluster_to_area)

    area_profile = (
        data.groupby("Area")
        .agg(
            Latitude=("Latitude", "mean"),
            Longitude=("Longitude", "mean"),
            Population=("Population", "mean"),
            MedianValue=("MedHouseVal", "median"),
            MedInc=("MedInc", "mean"),
        )
        .to_dict(orient="index")
    )

    return data, kmeans, coord_scaler, coords_scaled, cluster_to_area, area_profile


@st.cache_data(show_spinner=False)
def evaluate_cluster_quality(coords_scaled: np.ndarray, k_range=range(3, 11)):
    rng = np.random.RandomState(42)
    sample_size = min(4000, coords_scaled.shape[0])
    sample_idx = rng.choice(coords_scaled.shape[0], size=sample_size, replace=False)
    sample = coords_scaled[sample_idx]
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(sample)
        sil = silhouette_score(sample, km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


# ============================================================
# 6. MODEL TRAINING & BENCHMARKING
# ============================================================
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
    "AveOccup", "Latitude", "Longitude", "MarketMedianPrice",
    "RoomDensity", "BedroomRatio",
]

CANDIDATE_MODELS = {
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42),
    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=12, weights="distance"),
    "Ridge Regression": Ridge(alpha=1.0, random_state=42),
}


@st.cache_resource(show_spinner="Learning from housing patterns for the first time...")
def train_and_benchmark(data: pd.DataFrame):
    X, y = data[FEATURES], data["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results, leaderboard_rows = {}, []
    for name, estimator in CANDIDATE_MODELS.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        resid_std = float(np.std(y_test.values - preds))
        results[name] = {"model": estimator, "preds": preds, "metrics": {"MAE": mae, "RMSE": rmse, "R2": r2}, "resid_std": resid_std}
        leaderboard_rows.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("R2", ascending=False).reset_index(drop=True)
    best_model_name = leaderboard.iloc[0]["Model"]

    if hasattr(results[best_model_name]["model"], "feature_importances_"):
        importances = pd.Series(results[best_model_name]["model"].feature_importances_, index=FEATURES).sort_values(ascending=False)
    else:
        importances = pd.Series(dtype=float)

    return results, leaderboard, best_model_name, X_test, y_test, importances


df, kmeans_model, coord_scaler, coords_scaled_all, cluster_to_area, area_profile = load_and_process_data()
model_results, leaderboard_df, best_model_name, X_test, y_test, feature_importances = train_and_benchmark(df)
best = model_results[best_model_name]
model, metrics, resid_std, y_preds = best["model"], best["metrics"], best["resid_std"], best["preds"]

AREA_ORDER = [name for name, _ in VIZAG_AREAS_BY_TIER]

for key in ["chat_step", "chat_answers", "chat_log", "saved_valuations"]:
    if key not in st.session_state:
        st.session_state[key] = 0 if key == "chat_step" else ({} if key == "chat_answers" else [])


def income_to_medinc(monthly_income_inr: float) -> float:
    """Rescale an everyday monthly household income (INR) onto the model's
    internal income scale, so users never have to think in dataset units."""
    lo_income, hi_income = 15_000, 3_00_000
    lo_medinc, hi_medinc = 0.5, 15.0
    clipped = min(max(monthly_income_inr, lo_income), hi_income)
    frac = (clipped - lo_income) / (hi_income - lo_income)
    return lo_medinc + frac * (hi_medinc - lo_medinc)


def predict_home_value(area: str, house_age: float, total_rooms: float, bedrooms: float, family_size: float, monthly_income: float, chosen_model_name: str = None):
    """Friendly wrapper: takes plain-language answers, fills in the
    technical fields behind the scenes, and returns a home value estimate."""
    profile = area_profile[area]
    med_income = income_to_medinc(monthly_income)
    ave_occup = max(family_size, 0.5)
    room_density = total_rooms / ave_occup
    bedroom_ratio = bedrooms / max(total_rooms, 1)

    input_row = pd.DataFrame([{
        "MedInc": med_income, "HouseAge": house_age, "AveRooms": total_rooms,
        "AveBedrms": bedrooms, "Population": profile["Population"], "AveOccup": ave_occup,
        "Latitude": profile["Latitude"], "Longitude": profile["Longitude"],
        "MarketMedianPrice": profile["MedianValue"], "RoomDensity": room_density,
        "BedroomRatio": bedroom_ratio,
    }])[FEATURES]

    active_name = chosen_model_name or best_model_name
    active_model = model_results[active_name]["model"]
    active_resid_std = model_results[active_name]["resid_std"]

    pred_scaled = active_model.predict(input_row)[0]
    predicted_val_inr = usd_to_inr(pred_scaled * 100_000)
    lower_bound_inr = usd_to_inr(max(0, pred_scaled - 1.28 * active_resid_std) * 100_000)
    upper_bound_inr = usd_to_inr((pred_scaled + 1.28 * active_resid_std) * 100_000)
    area_median_inr = usd_to_inr(profile["MedianValue"] * 100_000)

    return {
        "area": area, "predicted_val_inr": predicted_val_inr, "lower_bound_inr": lower_bound_inr,
        "upper_bound_inr": upper_bound_inr, "area_median_inr": area_median_inr,
        "inputs": dict(Area=area, HouseAge=house_age, TotalRooms=total_rooms, Bedrooms=bedrooms, FamilySize=family_size, MonthlyIncome=monthly_income),
        "model_used": active_name,
    }


# ============================================================
# 7. HERO HEADER
# ============================================================
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-badge">\U0001F3E1 Vizag Ghar Value</div>
        <div class="hero-title">What's Your <span>Vizag Home</span> Really Worth?</div>
        <div class="hero-subtitle">
            Chat with Ghar Bot or fill a two-minute form — no real-estate jargon needed.
            Behind the scenes, the tool groups the city into micro-markets and uses a
            trained pricing model to give you a friendly, INR estimate with a fair range.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("\U0001F3E1 Vizag Ghar Value")
st.sidebar.caption(
    "An academic case study — Real Estate Pricing & Geographic Micro-Market "
    "Clustering — built on a public reference housing dataset and re-themed "
    "with Vizag locality names. See the **How this works** tab for the full "
    "data disclosure."
)
st.sidebar.markdown("---")
if st.session_state.saved_valuations:
    st.sidebar.markdown(f"**\U0001F4BE Saved estimates:** {len(st.session_state.saved_valuations)}")
    if st.sidebar.button("Clear saved estimates", use_container_width=True):
        st.session_state.saved_valuations = []
        st.rerun()

tab_chat, tab_quick, tab_areas, tab_expert, tab_faq = st.tabs([
    "\U0001F4AC Ask Ghar Bot",
    "\U0001F3E0 Quick Estimate",
    "\U0001F5FA\uFE0F Explore Areas",
    "\U0001F468\u200D\U0001F4BC For Real Estate Experts",
    "\u2753 How This Works",
])

# ============================================================
# 8. TAB: CHAT WITH GHAR BOT
# ============================================================
CHAT_STEPS = [
    {"key": "area", "q": "Hi, I'm Ghar Bot! \U0001F44B Let's find out what your home is worth. First — which part of Vizag is it in?", "type": "select", "options": AREA_ORDER},
    {"key": "age", "q": "Got it! Roughly how old is the house, in years?", "type": "number", "min": 0, "max": 60, "default": 10, "suffix": " years"},
    {"key": "rooms", "q": "How many rooms in total — bedrooms, hall and kitchen combined?", "type": "number", "min": 1, "max": 15, "default": 4, "suffix": " rooms"},
    {"key": "bedrooms", "q": "And how many of those are bedrooms?", "type": "number", "min": 1, "max": 6, "default": 2, "suffix": " bedrooms"},
    {"key": "family", "q": "How many people usually live in the home?", "type": "number", "min": 1, "max": 10, "default": 4, "suffix": " people"},
    {"key": "income", "q": "Last one — roughly what's the monthly household income? This is only used to gauge the neighbourhood's affordability level, nothing is stored or shared.", "type": "income", "min": 10000, "max": 500000, "default": 50000},
]

with tab_chat:
    st.caption("A quick back-and-forth — six simple questions, then your estimate.")

    for role, text in st.session_state.chat_log:
        with st.chat_message(role):
            st.write(text)

    if st.session_state.chat_step < len(CHAT_STEPS):
        step = CHAT_STEPS[st.session_state.chat_step]
        with st.chat_message("assistant"):
            st.write(step["q"])
            if step["type"] == "select":
                value = st.selectbox("Your answer", step["options"], key=f"chat_widget_{st.session_state.chat_step}", label_visibility="collapsed")
            elif step["type"] == "income":
                value = st.number_input("Your answer", min_value=step["min"], max_value=step["max"], value=step["default"], step=5000, key=f"chat_widget_{st.session_state.chat_step}", label_visibility="collapsed")
            else:
                value = st.number_input("Your answer", min_value=step["min"], max_value=step["max"], value=step["default"], step=1, key=f"chat_widget_{st.session_state.chat_step}", label_visibility="collapsed")

            if st.button("Send \u27A4", key=f"chat_send_{st.session_state.chat_step}", type="primary"):
                st.session_state.chat_answers[step["key"]] = value
                answer_text = f"{value}{step.get('suffix', '')}" if step["type"] != "income" else format_inr(value) + "/month"
                st.session_state.chat_log.append(("assistant", step["q"]))
                st.session_state.chat_log.append(("user", answer_text))
                st.session_state.chat_step += 1
                st.rerun()
    else:
        answers = st.session_state.chat_answers
        result = predict_home_value(
            answers["area"], answers["age"], answers["rooms"], answers["bedrooms"], answers["family"], answers["income"],
        )
        with st.chat_message("assistant"):
            st.write(
                f"Thanks! Based on a home like yours in **{result['area']}**, "
                f"here's what Ghar Bot estimates \U0001F447"
            )
            c1, c2, c3 = st.columns(3)
            c1.markdown(metric_card("\U0001F4B0", format_inr_short(result["predicted_val_inr"]), "Estimated value"), unsafe_allow_html=True)
            c2.markdown(metric_card("\U0001F4CF", f"{format_inr_short(result['lower_bound_inr'])} \u2013 {format_inr_short(result['upper_bound_inr'])}", "Fair range"), unsafe_allow_html=True)
            c3.markdown(metric_card("\U0001F3D8\uFE0F", format_inr_short(result["area_median_inr"]), f"Typical price in {result['area']}"), unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-note">In plain terms: a similar home in {result["area"]} '
                f'most likely sells somewhere between <b>{format_inr_short(result["lower_bound_inr"])}</b> '
                f'and <b>{format_inr_short(result["upper_bound_inr"])}</b>, with '
                f'<b>{format_inr_short(result["predicted_val_inr"])}</b> as the single best guess.</div>',
                unsafe_allow_html=True,
            )

        b1, b2 = st.columns(2)
        if b1.button("\U0001F4BE Save this estimate", use_container_width=True):
            st.session_state.saved_valuations.append({"label": f"Chat estimate {len(st.session_state.saved_valuations) + 1}", **result})
            st.toast("Saved!")
        if b2.button("\U0001F504 Start over", use_container_width=True):
            st.session_state.chat_step = 0
            st.session_state.chat_answers = {}
            st.session_state.chat_log = []
            st.rerun()

# ============================================================
# 9. TAB: QUICK ESTIMATE (NON-CHAT FORM)
# ============================================================
with tab_quick:
    st.markdown(section_head("Tell Us About the Home"), unsafe_allow_html=True)
    st.caption("Same idea as chatting with Ghar Bot, just as a simple form if you prefer that.")

    c1, c2 = st.columns(2)
    with c1:
        q_area = st.selectbox("Which part of Vizag is the home in?", AREA_ORDER, key="q_area")
        q_age = st.slider("How old is the house (years)?", 0, 60, 10, key="q_age")
        q_rooms = st.slider("Total rooms (bedrooms + hall + kitchen)", 1, 15, 4, key="q_rooms")
    with c2:
        q_bed = st.slider("Of those, how many are bedrooms?", 1, 6, 2, key="q_bed")
        q_family = st.slider("How many people live in the home?", 1, 10, 4, key="q_family")
        q_income = st.number_input("Approx. monthly household income (\u20B9)", min_value=10000, max_value=500000, value=50000, step=5000, key="q_income")

    if st.button("\u2728 Get My Estimate", type="primary", use_container_width=True):
        result = predict_home_value(q_area, q_age, q_rooms, q_bed, q_family, q_income)
        st.session_state["quick_result"] = result

    if "quick_result" in st.session_state:
        result = st.session_state["quick_result"]
        st.success(f"Here's the estimate for a home in {result['area']}:")
        r1, r2, r3 = st.columns(3)
        r1.markdown(metric_card("\U0001F4B0", format_inr_short(result["predicted_val_inr"]), "Estimated value"), unsafe_allow_html=True)
        r2.markdown(metric_card("\U0001F4CF", f"{format_inr_short(result['lower_bound_inr'])} \u2013 {format_inr_short(result['upper_bound_inr'])}", "Fair range"), unsafe_allow_html=True)
        r3.markdown(metric_card("\U0001F3D8\uFE0F", format_inr_short(result["area_median_inr"]), f"Typical price in {result['area']}"), unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=result["predicted_val_inr"],
            number={"prefix": "\u20B9", "valueformat": ",.0f", "font": {"size": 26}},
            title={"text": "Where this sits in the overall market", "font": {"size": 13}},
            gauge={
                "axis": {"range": [0, usd_to_inr(df["MedHouseVal"].max() * 100_000)]},
                "bar": {"color": VIOLET}, "bgcolor": "rgba(255,255,255,0.03)",
                "steps": [
                    {"range": [0, usd_to_inr(df["MedHouseVal"].quantile(0.33) * 100_000)], "color": "rgba(34,211,238,0.15)"},
                    {"range": [usd_to_inr(df["MedHouseVal"].quantile(0.33) * 100_000), usd_to_inr(df["MedHouseVal"].quantile(0.66) * 100_000)], "color": "rgba(139,92,246,0.2)"},
                    {"range": [usd_to_inr(df["MedHouseVal"].quantile(0.66) * 100_000), usd_to_inr(df["MedHouseVal"].max() * 100_000)], "color": "rgba(251,113,133,0.2)"},
                ],
            },
        ))
        st.plotly_chart(style_fig(gauge, height=250), use_container_width=True)

        report_md = (
            f"# Home Value Estimate\n\n**Generated:** {datetime.now().strftime('%d %b %Y, %H:%M')}\n\n"
            f"| Detail | Value |\n|---|---|\n"
            f"| Area | {result['area']} |\n"
            f"| House age | {result['inputs']['HouseAge']} years |\n"
            f"| Total rooms / bedrooms | {result['inputs']['TotalRooms']} / {result['inputs']['Bedrooms']} |\n"
            f"| Family size | {result['inputs']['FamilySize']} |\n"
            f"| **Estimated value** | **{format_inr(result['predicted_val_inr'])}** |\n"
            f"| Fair range | {format_inr(result['lower_bound_inr'])} \u2013 {format_inr(result['upper_bound_inr'])} |\n"
        )
        d1, d2 = st.columns(2)
        d1.download_button("\u2B07\uFE0F Download this estimate (.md)", report_md, file_name="home_value_estimate.md", use_container_width=True)
        if d2.button("\U0001F4BE Save this estimate", use_container_width=True, key="quick_save"):
            st.session_state.saved_valuations.append({"label": f"Quick estimate {len(st.session_state.saved_valuations) + 1}", **result})
            st.toast("Saved!")

# ============================================================
# 10. TAB: EXPLORE AREAS
# ============================================================
with tab_areas:
    st.markdown(section_head("Vizag Micro-Markets at a Glance"), unsafe_allow_html=True)
    st.caption("Each area below is a micro-market the model discovered by grouping homes with similar geography and pricing.")

    area_cards = st.columns(3)
    for i, (area_name, blurb) in enumerate(VIZAG_AREAS_BY_TIER):
        price = usd_to_inr(area_profile[area_name]["MedianValue"] * 100_000)
        with area_cards[i % 3]:
            st.markdown(
                f'<div class="area-card"><h4>{area_name}</h4>'
                f'<div class="price">{format_inr_short(price)}</div>'
                f'<p>{blurb}</p></div>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(section_head("How Prices Compare Across Areas"), unsafe_allow_html=True)
    compare_df = pd.DataFrame([
        {"Area": name, "Typical value": usd_to_inr(area_profile[name]["MedianValue"] * 100_000)}
        for name, _ in VIZAG_AREAS_BY_TIER
    ])
    bar = go.Figure(go.Bar(
        x=compare_df["Area"], y=compare_df["Typical value"], marker_color=CATEGORY_COLORS,
        text=[format_inr_short(v) for v in compare_df["Typical value"]], textposition="outside",
    ))
    bar.update_layout(title="Typical home value by area", yaxis_title="INR")
    st.plotly_chart(style_fig(bar, height=380), use_container_width=True)

    st.markdown(
        '<div class="section-note">This chart shows the typical (median) home value the model '
        "found for each micro-market. It's a starting point for comparing neighbourhoods, not a "
        "guarantee for any single property.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("\U0001F52C See the underlying geographic clustering pattern (technical)"):
        st.caption(
            "This plot shows how the model grouped homes geographically before naming the "
            "groups. Axes are relative positions from the reference dataset, not literal Vizag "
            "map coordinates — see 'How this works' for the full explanation."
        )
        map_fig = px.scatter(
            df, x="Longitude", y="Latitude", color=df["Area"],
            category_orders={"Area": AREA_ORDER}, opacity=0.6,
            color_discrete_sequence=CATEGORY_COLORS,
            labels={"color": "Area", "Longitude": "Relative position (east-west)", "Latitude": "Relative position (north-south)"},
        )
        map_fig.update_traces(marker=dict(size=5))
        st.plotly_chart(style_fig(map_fig, height=460), use_container_width=True)

# ============================================================
# 11. TAB: FOR REAL ESTATE EXPERTS (ALL THE TECHNICAL DETAIL)
# ============================================================
with tab_expert:
    st.markdown(section_head("Model Leaderboard"), unsafe_allow_html=True)
    st.caption("Four regression models were trained on the same features. The champion (starred) powers the estimates above by default.")

    lb_display = leaderboard_df.copy()
    lb_display["MAE"] = lb_display["MAE"].apply(lambda v: format_inr_short(usd_to_inr(v * 100_000)))
    lb_display["RMSE"] = lb_display["RMSE"].apply(lambda v: format_inr_short(usd_to_inr(v * 100_000)))
    lb_display["R2"] = lb_display["R2"].round(4)
    lb_display["Champion"] = lb_display["Model"].apply(lambda m: "\u2B50" if m == best_model_name else "")
    st.dataframe(lb_display[["Champion", "Model", "MAE", "RMSE", "R2"]], use_container_width=True, hide_index=True)

    m1, m2, m3 = st.columns(3)
    m1.markdown(metric_card("\U0001F3AF", f"{metrics['R2']:.3f}", "R\u00B2 score (champion)"), unsafe_allow_html=True)
    m2.markdown(metric_card("\U0001F4CF", format_inr_short(usd_to_inr(metrics['MAE'] * 100_000)), "Mean absolute error"), unsafe_allow_html=True)
    m3.markdown(metric_card("\U0001F4C9", format_inr_short(usd_to_inr(metrics['RMSE'] * 100_000)), "Root mean sq. error"), unsafe_allow_html=True)

    with st.expander("\U0001F4D6 What do R\u00B2, MAE and RMSE mean?"):
        st.markdown(
            "- **R\u00B2 (R-squared):** how much of the variation in home prices the model explains. "
            "1.0 would be a perfect model; the value above is out of 1.0.\n"
            "- **MAE (Mean Absolute Error):** on average, how far off a prediction is from the real price.\n"
            "- **RMSE (Root Mean Squared Error):** similar to MAE, but penalises big misses more heavily."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(section_head("Diagnostics \u2014 Champion Model"), unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        scatter = go.Figure()
        scatter.add_trace(go.Scatter(x=usd_to_inr(y_test * 100_000), y=usd_to_inr(y_preds * 100_000), mode="markers", marker=dict(color=CYAN, size=5, opacity=0.5), name="Predictions"))
        max_val = usd_to_inr(max(y_test.max(), y_preds.max()) * 100_000)
        scatter.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines", line=dict(color=ROSE, dash="dash"), name="Perfect prediction"))
        scatter.update_layout(title="Predicted vs. actual value", xaxis_title="Actual (INR)", yaxis_title="Predicted (INR)")
        st.plotly_chart(style_fig(scatter, height=360), use_container_width=True)
    with d2:
        residuals = usd_to_inr((y_test.values - y_preds) * 100_000)
        hist = go.Figure(go.Histogram(x=residuals, marker_color=VIOLET, nbinsx=40))
        hist.update_layout(title="Residual distribution", xaxis_title="Error (INR)", yaxis_title="Count")
        st.plotly_chart(style_fig(hist, height=360), use_container_width=True)

    if not feature_importances.empty:
        st.markdown(section_head("Feature Importance"), unsafe_allow_html=True)
        fi_fig = go.Figure(go.Bar(x=feature_importances.values, y=feature_importances.index, orientation="h", marker_color=CATEGORY_COLORS[0]))
        fi_fig.update_layout(title=f"What drives {best_model_name} predictions", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_fig(fi_fig, height=400), use_container_width=True)

    st.markdown(section_head("Choosing the Number of Micro-Markets"), unsafe_allow_html=True)
    quality_df = evaluate_cluster_quality(coords_scaled_all)
    q1, q2 = st.columns(2)
    with q1:
        elbow_fig = go.Figure(go.Scatter(x=quality_df["k"], y=quality_df["inertia"], mode="lines+markers", line=dict(color=CYAN, width=3), marker=dict(size=8)))
        elbow_fig.update_layout(title="Elbow method \u2014 inertia vs. k", xaxis_title="Number of clusters (k)", yaxis_title="Inertia")
        st.plotly_chart(style_fig(elbow_fig, height=340), use_container_width=True)
    with q2:
        sil_fig = go.Figure(go.Scatter(x=quality_df["k"], y=quality_df["silhouette"], mode="lines+markers", line=dict(color=EMERALD, width=3), marker=dict(size=8)))
        sil_fig.update_layout(title="Silhouette score vs. k", xaxis_title="Number of clusters (k)", yaxis_title="Silhouette score")
        st.plotly_chart(style_fig(sil_fig, height=340), use_container_width=True)
    best_k = int(quality_df.loc[quality_df["silhouette"].idxmax(), "k"])
    st.markdown(
        f'<div class="section-note">Silhouette score peaks at <b>k = {best_k}</b> on a held-out sample. '
        f"This app fixes k = {N_CLUSTERS} to match the six named Vizag areas used throughout the demo.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(section_head("Feature Correlation Heatmap"), unsafe_allow_html=True)
    corr_cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "MedHouseVal"]
    corr = df[corr_cols].corr().round(2)
    heat = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale=[[0, ROSE], [0.5, INK_2], [1, CYAN]], zmid=0, text=corr.values, texttemplate="%{text}"))
    heat.update_layout(title="Correlation between core dataset features")
    st.plotly_chart(style_fig(heat, height=420), use_container_width=True)

    st.markdown(section_head("Raw Reference Data"), unsafe_allow_html=True)
    st.caption(f"Showing all {len(df):,} housing-block records used to train the model, with Vizag area labels attached.")
    display_view = df.copy()
    display_view["ValueINR"] = display_view["MedHouseVal"].apply(lambda v: format_inr_short(usd_to_inr(v * 100_000)))
    st.dataframe(
        display_view[["Area", "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "ValueINR"]],
        use_container_width=True, height=320,
    )
    st.download_button("\u2B07\uFE0F Download full reference dataset (.csv)", df.to_csv(index=False).encode("utf-8"), file_name="vizag_reference_data.csv", use_container_width=True)

# ============================================================
# 12. TAB: HOW THIS WORKS / FAQ
# ============================================================
with tab_faq:
    st.markdown(section_head("How This Works"), unsafe_allow_html=True)
    st.markdown(
        """
1. **We look at where homes are.** The tool groups thousands of homes into
   six "micro-markets" — areas where homes tend to be priced similarly
   because of their location. These six groups are labelled with real Vizag
   locality names (Gajuwaka, Seethammadhara, Dwaraka Nagar, Madhurawada,
   MVP Colony, Rushikonda) so they're easy to relate to.
2. **We learn from patterns in similar homes.** A model studies thousands
   of past homes — their size, age, number of rooms, and area — to learn
   how those things relate to price.
3. **You answer six simple questions.** No technical terms — just area,
   age, rooms, bedrooms, family size, and rough income.
4. **The model gives you a number, and a range.** The single number is the
   model's best guess. The range (a "fair range") accounts for the fact
   that no model is perfect — real prices for similar homes usually fall
   somewhere in that band.
        """
    )

    st.markdown(section_head("Important: What Data This Is Built On"), unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note warn">This is an academic case study, not a live property '
        "listings feed. The prices, coordinates and population figures come from a well-known "
        "public housing dataset (the Scikit-Learn California Housing dataset), used because it's "
        "a standard, freely available dataset for practising this kind of pricing model. The six "
        "clusters the model finds are labelled with real Vizag locality names, ordered from more "
        "affordable to more premium, purely to make the demo relatable. The exact rupee figures "
        "should be read as an illustration of the technique, not as real Vizag market prices.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(section_head("A Few Terms, in Plain English"), unsafe_allow_html=True)
    for term, meaning in QUESTIONS_GLOSSARY.items():
        pretty = {"area": "Area", "age": "House age", "rooms": "Total rooms", "bedrooms": "Bedrooms", "family": "Family size", "income": "Monthly income"}[term]
        st.markdown(f"- **{pretty}:** {meaning}")
    st.markdown(
        "- **Micro-market:** a small cluster of homes that tend to sell for similar prices "
        "because they're geographically close together.\n"
        "- **Fair range:** the band of prices a similar home most likely falls within, based on "
        "how consistent the model's past predictions have been.\n"
        "- **Champion model:** out of several tried, the one that predicted prices most accurately "
        "on homes it hadn't seen before."
    )