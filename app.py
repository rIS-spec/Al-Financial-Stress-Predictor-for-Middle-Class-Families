import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FinanceIQ · ML Dashboard",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  — dark editorial luxury theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg:       #0a0d12;
    --surface:  #111520;
    --border:   #1e2535;
    --accent:   #c8a96e;
    --accent2:  #4ecca3;
    --red:      #e05c5c;
    --text:     #e8e4db;
    --muted:    #6b7280;
    --card-bg:  #131926;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
    background-color: var(--bg);
}
.stApp { background-color: var(--bg); }
.block-container { padding: 2rem 2.5rem; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: 'Playfair Display', serif;
    color: var(--accent);
    font-size: 1.1rem;
    letter-spacing: .08em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    padding-bottom: .5rem;
    margin-bottom: .8rem;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label { color: var(--muted) !important; font-size: .82rem; }

/* ── Page title ── */
.page-header {
    display: flex; align-items: baseline; gap: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.2rem; margin-bottom: 2rem;
}
.page-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem; font-weight: 900;
    color: var(--text);
    margin: 0; line-height: 1;
}
.page-header .sub {
    font-size: .85rem; color: var(--accent);
    letter-spacing: .14em; text-transform: uppercase;
}

/* ── KPI Cards ── */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
.kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 6px;
    padding: 1.2rem 1.4rem;
}
.kpi-card.green { border-top-color: var(--accent2); }
.kpi-card.red   { border-top-color: var(--red); }
.kpi-label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.kpi-value { font-family: 'Playfair Display', serif; font-size: 2rem; color: var(--text); margin: .2rem 0; }
.kpi-delta { font-size: .78rem; color: var(--muted); }

/* ── Section headers ── */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem; font-weight: 700;
    color: var(--accent);
    border-left: 3px solid var(--accent);
    padding-left: .8rem;
    margin: 1.8rem 0 1rem;
}

/* ── Metric pill badges ── */
.badge {
    display: inline-block;
    padding: .18rem .65rem;
    border-radius: 20px;
    font-size: .75rem;
    font-weight: 500;
    letter-spacing: .06em;
    margin-right: .4rem;
}
.badge-green { background: rgba(78,204,163,.15); color: var(--accent2); border: 1px solid rgba(78,204,163,.3); }
.badge-gold  { background: rgba(200,169,110,.12); color: var(--accent);  border: 1px solid rgba(200,169,110,.3); }
.badge-red   { background: rgba(224,92,92,.12);   color: var(--red);    border: 1px solid rgba(224,92,92,.3); }

/* ── Streamlit buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #0a0d12 !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    letter-spacing: .06em !important;
    padding: .55rem 1.6rem !important;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .85 !important; }

/* ── DataFrames ── */
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 6px !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid var(--border); gap: 0; }
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--muted);
    font-size: .85rem;
    letter-spacing: .06em;
    padding: .7rem 1.4rem;
    border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
    background: transparent !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 1px dashed var(--border) !important;
    background: var(--card-bg) !important;
    border-radius: 6px;
}

/* ── Selectbox / slider accent ── */
[data-baseweb="select"] > div { background: var(--card-bg) !important; border-color: var(--border) !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background: var(--accent) !important; }

/* ── Chart backgrounds ── */
.stPlotlyChart { background: transparent !important; }

/* ── Prediction result box ── */
.prediction-box {
    border-radius: 8px;
    padding: 1.5rem 2rem;
    text-align: center;
    margin-top: 1rem;
}
.pred-yes { background: rgba(78,204,163,.1); border: 1px solid var(--accent2); }
.pred-no  { background: rgba(224,92,92,.1);  border: 1px solid var(--red); }
.pred-icon { font-size: 2.8rem; }
.pred-label { font-family: 'Playfair Display', serif; font-size: 1.6rem; margin: .4rem 0; }
.pred-sub { font-size: .85rem; color: var(--muted); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def set_plot_style():
    plt.rcParams.update({
        "figure.facecolor":  "#131926",
        "axes.facecolor":    "#131926",
        "axes.edgecolor":    "#1e2535",
        "axes.labelcolor":   "#e8e4db",
        "xtick.color":       "#6b7280",
        "ytick.color":       "#6b7280",
        "text.color":        "#e8e4db",
        "grid.color":        "#1e2535",
        "grid.linestyle":    "--",
        "grid.linewidth":    0.5,
    })
    sns.set_style("darkgrid", {"axes.facecolor": "#131926", "grid.color": "#1e2535"})

def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130, facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

@st.cache_data(show_spinner=False)
def load_and_process(file_bytes):
    df = pd.read_csv(io.BytesIO(file_bytes))
    try:
        df['date'] = pd.to_datetime(df['date'])
    except:
        pass
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include=['object']).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna('Unknown', inplace=True)
    return df

@st.cache_resource(show_spinner=False)
def train_model(file_bytes):
    df = load_and_process(file_bytes)
    target = 'savings_goal_met'
    drop_cols = [c for c in ['date', 'user_id'] if c in df.columns]
    features_df = df.drop(columns=drop_cols + [target], errors='ignore')
    features_df = pd.get_dummies(features_df, drop_first=True)
    X, y = features_df, df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_train_pred = clf.predict(X_train)
    return clf, X_train, X_test, y_train, y_test, y_pred, y_train_pred, features_df.columns.tolist()

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    uploaded = st.file_uploader("Upload Dataset (CSV)", type=["csv"])
    st.markdown("---")
    st.markdown("## 🔬 Model Settings")
    n_estimators = st.slider("Trees in Forest", 50, 500, 100, 50)
    test_size = st.slider("Test Split %", 10, 40, 20, 5)
    st.markdown("---")
    st.markdown("## 📊 Viz Options")
    palette = st.selectbox("Color Palette", ["mako", "rocket", "viridis", "crest", "Blues"])
    show_pairplot = st.checkbox("Show Pair Plot", value=False)

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <h1>FinanceIQ</h1>
  <span class="sub">Personal Finance ML Dashboard</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MAIN CONTENT
# ─────────────────────────────────────────────
if uploaded is None:
    st.markdown("""
    <div style="text-align:center; padding: 4rem 2rem; border: 1px dashed #1e2535; border-radius: 12px; background: #111520; margin-top:2rem">
        <div style="font-size:3.5rem">💹</div>
        <h2 style="font-family:'Playfair Display',serif; color:#c8a96e; margin:.8rem 0 .4rem">Upload Your Dataset</h2>
        <p style="color:#6b7280; max-width:460px; margin:0 auto; font-size:.9rem">
            Drop your <code>personal_finance_tracker_dataset.csv</code> into the sidebar uploader to activate the full dashboard — EDA, ML training, and live predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load Data ──
if uploaded is None:
    st.stop()

file_bytes = uploaded.getvalue()   # safer than .read() — works after seek resets
df = load_and_process(file_bytes)

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Overview", "📊 EDA", "🤖 ML Model", "🎯 Predict"])

set_plot_style()

# ═══════════════════════════════════════════════
#  TAB 1 — DATA OVERVIEW
# ═══════════════════════════════════════════════
with tab1:
    # KPI row
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    rows, cols = df.shape
    num_num = df.select_dtypes(include=[np.number]).columns.nunique()
    num_cat = df.select_dtypes(include='object').columns.nunique()
    missing_pct = (df.isnull().sum().sum() / (rows * cols) * 100)

    for col_obj, label, val, delta, cls in [
        (kpi1, "Total Records",      f"{rows:,}",            "rows in dataset",       ""),
        (kpi2, "Features",           f"{cols}",              f"{num_num} numeric · {num_cat} categorical", "green"),
        (kpi3, "Missing Values",     f"{missing_pct:.1f}%",  "after imputation: 0%",  "red" if missing_pct > 5 else "green"),
        (kpi4, "Target Balance",     "",                      "",                      ""),
    ]:
        if label == "Target Balance" and 'savings_goal_met' in df.columns:
            rate = df['savings_goal_met'].mean() * 100
            val   = f"{rate:.1f}%"
            delta = "savings goal met"
            cls   = "green" if rate >= 50 else "red"
        with col_obj:
            st.markdown(f"""
            <div class="kpi-card {cls}">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-delta">{delta}</div>
            </div>""", unsafe_allow_html=True)

    # Dataset preview
    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=320)

    # Descriptive stats
    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    desc = df.describe().T.style.background_gradient(cmap="mako", axis=0)
    st.dataframe(desc, use_container_width=True)

    # Missing values chart
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        st.markdown('<div class="section-title">Missing Values</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10, 3))
        missing.sort_values(ascending=True).plot(kind='barh', ax=ax, color='#e05c5c')
        ax.set_xlabel("Count")
        ax.set_title("Missing Values per Column")
        st.pyplot(fig)
        plt.close()
    else:
        st.success("✅ No missing values detected after imputation.")


# ═══════════════════════════════════════════════
#  TAB 2 — EDA
# ═══════════════════════════════════════════════
with tab2:
    num_features = ['monthly_income', 'monthly_expense_total', 'savings_rate',
                    'budget_goal', 'credit_score', 'debt_to_income_ratio']
    available_num = [c for c in num_features if c in df.columns]

    # Distribution histograms
    st.markdown('<div class="section-title">Distribution of Key Numeric Features</div>', unsafe_allow_html=True)
    if available_num:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        axes = axes.flatten()
        for i, col in enumerate(available_num[:6]):
            sns.histplot(df[col], kde=True, bins=30, ax=axes[i],
                         color='#c8a96e', edgecolor='none')
            axes[i].set_title(col, fontsize=10)
            axes[i].set_xlabel("")
        for j in range(i + 1, 6):
            axes[j].set_visible(False)
        fig.tight_layout(pad=2)
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.markdown('<div class="section-title">Correlation Heatmap</div>', unsafe_allow_html=True)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] >= 4:
        fig, ax = plt.subplots(figsize=(14, 10))
        corr = numeric_df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, annot=True, cmap=palette, fmt='.2f', ax=ax,
                    mask=mask, linewidths=.3, linecolor='#0a0d12',
                    annot_kws={"size": 7})
        ax.set_title("Feature Correlation Matrix", pad=12)
        st.pyplot(fig)
        plt.close()

    # Categorical plots
    col_a, col_b = st.columns(2)

    if 'income_type' in df.columns:
        with col_a:
            st.markdown('<div class="section-title">Income Type Distribution</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(7, 4))
            order = df['income_type'].value_counts().index
            sns.countplot(data=df, x='income_type', order=order, ax=ax,
                          palette="mako", edgecolor='none')
            ax.set_xlabel("")
            ax.set_title("")
            plt.xticks(rotation=30, ha='right')
            st.pyplot(fig)
            plt.close()

    if 'financial_scenario' in df.columns and 'monthly_income' in df.columns:
        with col_b:
            st.markdown('<div class="section-title">Income by Financial Scenario</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(7, 4))
            order = df['financial_scenario'].value_counts().index
            sns.boxplot(data=df, x='financial_scenario', y='monthly_income',
                        order=order, ax=ax, palette="rocket")
            ax.set_xlabel("")
            plt.xticks(rotation=30, ha='right')
            st.pyplot(fig)
            plt.close()

    if 'income_type' in df.columns and 'credit_score' in df.columns:
        st.markdown('<div class="section-title">Credit Score by Income Type</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.violinplot(data=df, x='income_type', y='credit_score', ax=ax,
                       palette="crest", inner='quartile')
        ax.set_xlabel("")
        ax.set_title("")
        st.pyplot(fig)
        plt.close()

    # Optional pair plot
    if show_pairplot and available_num:
        st.markdown('<div class="section-title">Pair Plot</div>', unsafe_allow_html=True)
        st.info("Generating pair plot — may take a moment…")
        selected = available_num[:4]
        hue = 'savings_goal_met' if 'savings_goal_met' in df.columns else None
        pair_fig = sns.pairplot(df[selected + ([hue] if hue else [])],
                                hue=hue, plot_kws={'alpha': 0.4},
                                palette=['#c8a96e', '#4ecca3'])
        pair_fig.fig.set_facecolor('#131926')
        st.pyplot(pair_fig.fig)
        plt.close()


# ═══════════════════════════════════════════════
#  TAB 3 — ML MODEL
# ═══════════════════════════════════════════════
with tab3:
    if 'savings_goal_met' not in df.columns:
        st.error("Target column `savings_goal_met` not found in dataset.")
    else:
        with st.spinner("🔄 Training Random Forest…"):
            clf, X_train, X_test, y_train, y_test, y_pred, y_train_pred, feat_names = train_model(file_bytes)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc  = accuracy_score(y_test, y_pred)
        report_dict = classification_report(y_test, y_pred, output_dict=True)

        # KPI bar
        c1, c2, c3, c4 = st.columns(4)
        for col_obj, label, val, cls in [
            (c1, "Train Accuracy", f"{train_acc*100:.2f}%", "green"),
            (c2, "Test Accuracy",  f"{test_acc*100:.2f}%",  "green" if test_acc > .75 else ""),
            (c3, "Precision",      f"{report_dict['weighted avg']['precision']*100:.1f}%", ""),
            (c4, "F1-Score",       f"{report_dict['weighted avg']['f1-score']*100:.1f}%", ""),
        ]:
            with col_obj:
                st.markdown(f"""
                <div class="kpi-card {cls}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-title">Classification Report</div>', unsafe_allow_html=True)
        report_df = pd.DataFrame(report_dict).T.drop(['accuracy'], errors='ignore')
        report_df = report_df[['precision', 'recall', 'f1-score', 'support']].dropna()
        st.dataframe(report_df.style.background_gradient(cmap="mako", subset=['precision', 'recall', 'f1-score']),
                     use_container_width=True)

        col_left, col_right = st.columns([1, 1])

        # Confusion Matrix
        with col_left:
            st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        linewidths=1, linecolor='#0a0d12',
                        annot_kws={"size": 14, "weight": "bold"})
            ax.set_xlabel("Predicted", fontsize=11)
            ax.set_ylabel("Actual", fontsize=11)
            ax.set_title("Confusion Matrix", pad=10)
            st.pyplot(fig)
            plt.close()

        # Feature Importance
        with col_right:
            st.markdown('<div class="section-title">Feature Importance (Permutation)</div>', unsafe_allow_html=True)
            with st.spinner("Computing permutation importance…"):
                result = permutation_importance(clf, X_test, y_test,
                                                n_repeats=5, random_state=42, n_jobs=1)
            sorted_idx = result.importances_mean.argsort()[-20:]
            fig, ax = plt.subplots(figsize=(7, 6))
            colors = plt.cm.viridis(np.linspace(0.3, 0.85, len(sorted_idx)))
            ax.barh(range(len(sorted_idx)),
                    result.importances_mean[sorted_idx],
                    color=colors, edgecolor='none')
            labels = [feat_names[i] if i < len(feat_names) else f"F{i}" for i in sorted_idx]
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("Mean Permutation Importance")
            ax.set_title("Top 20 Features")
            st.pyplot(fig)
            plt.close()

        # Native RF feature importance
        st.markdown('<div class="section-title">Gini-based Feature Importance (Top 20)</div>', unsafe_allow_html=True)
        importances = clf.feature_importances_
        indices = np.argsort(importances)[-20:]
        fig, ax = plt.subplots(figsize=(14, 5))
        colors = plt.cm.plasma(np.linspace(0.3, 0.85, len(indices)))
        ax.bar(range(len(indices)), importances[indices], color=colors, edgecolor='none')
        ax.set_xticks(range(len(indices)))
        ax.set_xticklabels(
            [feat_names[i] if i < len(feat_names) else f"F{i}" for i in indices],
            rotation=45, ha='right', fontsize=8
        )
        ax.set_title("Random Forest Feature Importances (Gini)")
        st.pyplot(fig)
        plt.close()


# ═══════════════════════════════════════════════
#  TAB 4 — PREDICT
# ═══════════════════════════════════════════════
with tab4:
    if 'savings_goal_met' not in df.columns:
        st.error("Target column `savings_goal_met` not found in dataset.")
    else:
        st.markdown('<div class="section-title">Live Prediction — Will this user meet their savings goal?</div>', unsafe_allow_html=True)

        clf, X_train, X_test, y_train, y_test, y_pred, y_train_pred, feat_names = train_model(file_bytes)

        # Build input form from key numeric features
        num_cols = ['monthly_income', 'monthly_expense_total', 'savings_rate',
                    'budget_goal', 'credit_score', 'debt_to_income_ratio']
        available = [c for c in num_cols if c in df.columns]

        with st.form("predict_form"):
            st.markdown("#### Enter User Financial Profile")
            form_cols = st.columns(3)
            inputs = {}
            range_config = {
                'monthly_income':        (0.0,   500000.0, 50000.0, 1000.0,  "%.0f"),
                'monthly_expense_total': (0.0,   500000.0, 35000.0, 1000.0,  "%.0f"),
                'savings_rate':          (0.0,   1.0,      0.30,    0.01,    "%.2f"),
                'budget_goal':           (0.0,   500000.0, 15000.0, 1000.0,  "%.0f"),
                'credit_score':          (300.0, 900.0,    700.0,   10.0,    "%.0f"),
                'debt_to_income_ratio':  (0.0,   5.0,      0.35,    0.05,    "%.2f"),
            }
            for i, col in enumerate(available):
                cfg = range_config.get(col, (
                    float(df[col].min()), float(df[col].max()),
                    float(df[col].mean()), float((df[col].max()-df[col].min())/100), "%.2f"
                ))
                with form_cols[i % 3]:
                    inputs[col] = st.number_input(
                        col.replace('_', ' ').title(),
                        min_value=cfg[0],
                        max_value=cfg[1],
                        value=cfg[2],
                        step=cfg[3],
                        format=cfg[4]
                    )

            # Categorical inputs
            cat_inputs = {}
            cat_feats = ['income_type', 'financial_scenario']
            for cf in cat_feats:
                if cf in df.columns:
                    opts = df[cf].dropna().unique().tolist()
                    cat_inputs[cf] = st.selectbox(cf.replace('_', ' ').title(), opts)

            submitted = st.form_submit_button("🔮  Predict Now")

        if submitted:
            # Build a single row matching training features
            drop_cols = [c for c in ['date', 'user_id', 'savings_goal_met'] if c in df.columns]
            template = df.drop(columns=drop_cols, errors='ignore').iloc[[0]].copy()

            for col, val in inputs.items():
                if col in template.columns:
                    template[col] = val
            for col, val in cat_inputs.items():
                if col in template.columns:
                    template[col] = val

            template_dummies = pd.get_dummies(template, drop_first=True)

            # Align columns
            for fc in feat_names:
                if fc not in template_dummies.columns:
                    template_dummies[fc] = 0
            template_dummies = template_dummies[feat_names]

            prediction = clf.predict(template_dummies)[0]
            proba = clf.predict_proba(template_dummies)[0]
            conf = max(proba) * 100

            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box pred-yes">
                    <div class="pred-icon">🎯</div>
                    <div class="pred-label" style="color:#4ecca3">Savings Goal: MET</div>
                    <div class="pred-sub">Confidence: {conf:.1f}%</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box pred-no">
                    <div class="pred-icon">⚠️</div>
                    <div class="pred-label" style="color:#e05c5c">Savings Goal: NOT MET</div>
                    <div class="pred-sub">Confidence: {conf:.1f}%</div>
                </div>""", unsafe_allow_html=True)

            # Probability bar
            st.markdown("#### Prediction Probabilities")
            prob_df = pd.DataFrame({
                "Outcome": ["Goal NOT Met", "Goal Met"],
                "Probability": proba
            })
            fig, ax = plt.subplots(figsize=(6, 2.5))
            bars = ax.barh(prob_df["Outcome"], prob_df["Probability"],
                           color=['#e05c5c', '#4ecca3'], edgecolor='none', height=0.45)
            for bar, p in zip(bars, proba):
                ax.text(bar.get_width() + .01, bar.get_y() + bar.get_height() / 2,
                        f"{p*100:.1f}%", va='center', fontsize=10)
            ax.set_xlim(0, 1.15)
            ax.set_xlabel("Probability")
            ax.set_title("Model Output Probabilities")
            st.pyplot(fig)
            plt.close()

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem; color:#2e3a4e; font-size:.75rem; border-top:1px solid #1e2535; margin-top:3rem">
    FinanceIQ · Built with Streamlit &amp; scikit-learn · RandomForest Classifier
</div>
""", unsafe_allow_html=True)