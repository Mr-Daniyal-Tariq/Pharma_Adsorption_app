"""
Adsorption Capacity Predictor (Stage 3 - hosted ML application)
Frontend + backend in one Streamlit app. The model is trained on start-up from the Excel file
in this folder, using the same cleaning / leakage rules as the notebook (Ml_model_new.ipynb).
"""
import os, io, glob, re, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import plotly.graph_objects as go
from matplotlib.colors import to_hex
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.patches import Rectangle


def _hex(c):
    try:
        return to_hex(c)
    except Exception:
        return None


def show(fig):
    """Render a matplotlib figure as an interactive Plotly chart (zoom, pan, hover, toggle legend)."""
    try:
        axes = fig.get_axes()
        if len(axes) != 1:
            raise ValueError
        ax = axes[0]
        pf = go.Figure()
        for ln in ax.lines:
            x, y = map(np.asarray, ln.get_data())
            lab = ln.get_label()
            lab = None if lab.startswith("_") else lab
            col = _hex(ln.get_color())
            dash = {"--": "dash", ":": "dot", "-.": "dashdot"}.get(ln.get_linestyle(), "solid")
            if ln.get_transform() != ax.transData and len(x) == 2:   # axvline / axhline
                if x[0] == x[1] and set(y) <= {0, 1}:
                    pf.add_vline(x=float(x[0]), line_dash=dash, line_color=col)
                    continue
                if y[0] == y[1] and set(x) <= {0, 1}:
                    pf.add_hline(y=float(y[0]), line_dash=dash, line_color=col)
                    continue
            mode = "lines" if ln.get_linestyle() not in ("None", "") else "markers"
            pf.add_trace(go.Scatter(x=x, y=y, mode=mode, name=lab or "", showlegend=bool(lab),
                                    line=dict(color=col, dash=dash), marker=dict(color=col)))
        for coll in ax.collections:
            lab = coll.get_label(); lab = None if lab.startswith("_") else lab
            fc = coll.get_facecolor()
            col = _hex(fc[0]) if len(fc) else None
            if isinstance(coll, PathCollection):
                off = coll.get_offsets()
                cols = [_hex(c) for c in fc] if len(fc) == len(off) else col
                pf.add_trace(go.Scatter(x=off[:, 0], y=off[:, 1], mode="markers", name=lab or "",
                                        showlegend=bool(lab), marker=dict(color=cols, size=6)))
            elif isinstance(coll, PolyCollection):
                for p in coll.get_paths():
                    v = p.vertices
                    pf.add_trace(go.Scatter(x=v[:, 0], y=v[:, 1], fill="toself", mode="lines",
                                            line=dict(width=0), fillcolor=col, opacity=0.25,
                                            name=lab or "", showlegend=bool(lab), hoverinfo="skip"))
        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        if bars:
            horiz = len({round(b.get_x(), 9) for b in bars}) == 1
            yt = [t.get_text() for t in (ax.get_yticklabels() if horiz else ax.get_xticklabels())]
            for b in bars:
                c = _hex(b.get_facecolor())
                if horiz:
                    yc = b.get_y() + b.get_height() / 2
                    pf.add_trace(go.Bar(x=[b.get_width()], y=[yc], base=[b.get_x()], orientation="h",
                                        width=b.get_height(), marker_color=c, showlegend=False))
                else:
                    pf.add_trace(go.Bar(x=[b.get_x() + b.get_width() / 2], y=[b.get_height()],
                                        base=[b.get_y()], width=b.get_width(), marker_color=c, showlegend=False))
            ticks = ax.get_yticks() if horiz else ax.get_xticks()
            if any(yt):
                axis = dict(tickvals=list(ticks), ticktext=yt)
                pf.update_yaxes(**axis) if horiz else pf.update_xaxes(**axis)
        if ax.get_xscale() == "log": pf.update_xaxes(type="log")
        if ax.get_yscale() == "log": pf.update_yaxes(type="log")
        pf.update_layout(title=ax.get_title(), xaxis_title=ax.get_xlabel(), yaxis_title=ax.get_ylabel(),
                         template="plotly_white", height=int(fig.get_figheight() * 95) + 80,
                         margin=dict(l=10, r=10, t=50, b=10), hovermode="closest", barmode="overlay")
        st.plotly_chart(pf, use_container_width=True)
    except Exception:
        st.pyplot(fig)   # fallback for figures the converter does not handle
    plt.close(fig)

# ----------------------------------------------------------------------------------------
# SETTINGS  (edit here if your column names / units differ)
# ----------------------------------------------------------------------------------------
SEED = 42
TARGET = "Capacity"                  # q, mg/g
C0_COL = "Initial concentration"     # C0, mg/L
DOSE_COL = "Adsorbent dosage"        # D, g/L
CE_COL = "Final concentration"       # Ce, mg/L  (used ONLY to build the target, never as an input)
ADS_COL = "Adsorbent"                # identity column (not a model input)
CAT_COLS = ["Pollutant", "Wastewater type", "Adsorption type"]
N_TREES = 200
AUTHOR = "Muhammad Daniyal Tariq"
REG_NO = "2023-CH-243"
INSTITUTE = "Department of Chemical Engineering, UET Lahore (Kala Shah Kaku Campus)"

# Units are matched by pattern on the column name. Check these against your data sheet!
UNIT_RULES = [
    (r"initial conc", "mg/L"), (r"dos", "g/L"), (r"(^|\s)ph$|^ph\b", "-"), (r"pzc", "-"),
    (r"pyrolysis.*temp", "°C"), (r"pyrolysis.*time|residence", "min"), (r"heating", "°C/min"),
    (r"surface", "m²/g"), (r"pore.*(size|diam|width)", "nm"), (r"pore", "cm³/g"),
    (r"humic", "mg/L"), (r"ion conc|ionic", "mol/L"),
    (r"time", "min"), (r"temp", "°C"), (r"rpm|agitation|speed|shak", "rpm"),
    (r"volume", "L"), (r"^(c|h|o|n|s)$|^ash$|carbon|oxygen|hydrogen", "wt %"),
]
UNIT_OVERRIDES = {}   # e.g. {"Pyrolysis time": "h"}


def unit_of(col):
    if col in UNIT_OVERRIDES:
        return UNIT_OVERRIDES[col]
    for pat, u in UNIT_RULES:
        if re.search(pat, col.strip().lower()):
            return u
    return ""


def label(col):
    u = unit_of(col)
    return f"{col} ({u})" if u and u != "-" else col


# Plain-language chemical-engineering reading of each kind of input (used in the analysis section)
EXPLAIN_RULES = [
    (r"initial conc",
     "C0 is the driving force for mass transfer into the pores. At low C0 many sites are free, so q rises almost "
     "linearly. At high C0 the sites fill up and q levels off (Langmuir-type saturation, q -> qmax). Removal % "
     "usually falls because the same number of sites faces more molecules."),
    (r"dos",
     "Dose sets the number of surface sites in the batch. More adsorbent gives higher removal % but with "
     "diminishing returns. Capacity q (mg per g) goes DOWN because q = (C0 - Ce)/D, so the same pollutant is "
     "shared between more grams of adsorbent."),
    (r"^ph$",
     "pH controls the surface charge of the adsorbent (compare with its pH of zero charge) and the charge of the "
     "drug molecule (compare with its pKa). Attraction between opposite charges raises uptake; repulsion lowers "
     "it. Neutral molecules adsorb mainly by hydrophobic and pi-pi interactions."),
    (r"pyrolysis.*temp",
     "Higher pyrolysis temperature usually gives more aromatic, more porous carbon with fewer oxygen groups. "
     "That favours pi-pi and pore-filling uptake but can reduce hydrogen-bonding sites."),
    (r"pyrolysis",
     "Pyrolysis conditions fix the pore structure and surface chemistry of the adsorbent, so they act as a "
     "'fingerprint' of the material."),
    (r"contact|time",
     "Time shows kinetics: uptake is fast at first (outer surface, large driving force) and slows as pores fill "
     "and intraparticle diffusion takes over, until equilibrium (pseudo-second-order behaviour is typical)."),
    (r"temp",
     "Temperature tells you the heat of adsorption. If q rises with T the process is endothermic (also helped by "
     "faster diffusion); if q falls with T it is exothermic (physisorption is weakened at high T)."),
    (r"rpm|agitation|speed|shak",
     "Mixing speed reduces the liquid-film resistance around the particle. Once the film is thin enough, more "
     "rpm gives no further benefit."),
    (r"volume",
     "Solution volume changes the dose-to-volume ratio and the total amount of pollutant in the batch."),
    (r"surface",
     "Surface area is the amount of available interface. More area usually means more sites, but only the area "
     "that molecules can actually enter (matching pore size) counts."),
    (r"pore",
     "Pore volume and size decide if drug molecules can enter and how much can be stored (micropore filling)."),
    (r"ionic",
     "Ionic strength compresses the electrical double layer and ions compete for sites."),
    (r"^(c|h|o|n|s)$|carbon|oxygen|hydrogen|ash",
     "Elemental composition describes surface chemistry: more carbon means more aromatic, hydrophobic surface; "
     "more oxygen means more polar groups (H-bonding, charge)."),
]


def explain(col):
    for pat, txt in EXPLAIN_RULES:
        if re.search(pat, col.strip().lower()):
            return txt
    return "No built-in explanation for this variable. Relate its trend to site availability, driving force or mass-transfer resistance."


# ----------------------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------------------
def find_data_file():
    here = os.path.dirname(os.path.abspath(__file__))
    for pat in ("*.xlsx", "data/*.xlsx"):
        files = sorted(f for f in glob.glob(os.path.join(here, pat)) if "~$" not in f)
        if files:
            return files[0]
    return None


@st.cache_data(show_spinner="Loading data...")
def load_raw(source):
    if isinstance(source, (bytes, bytearray)):
        return pd.read_excel(io.BytesIO(source))
    return pd.read_excel(source)


def clean(raw):
    raw = raw.copy()
    raw.columns = raw.columns.astype(str).str.strip()
    df = raw.drop_duplicates().reset_index(drop=True)
    n_neg = int((df[TARGET] < 0).sum())
    df[TARGET] = df[TARGET].clip(lower=0)
    return df, len(raw) - len(df), n_neg


def split_xy(df):
    X = df.drop(columns=[c for c in (TARGET, CE_COL, ADS_COL) if c in df.columns])
    return X


def add_eng(X):
    X = X.copy()
    C0 = X[C0_COL].astype(float)
    D = X[DOSE_COL].astype(float)
    X["ln_dose"] = np.log(D)
    X["ln_C0"] = np.log(C0)
    X["C0_over_D"] = C0 / D
    X["ln_C0_over_D"] = np.log(C0 / D)
    return X


# ----------------------------------------------------------------------------------------
# MODELS
# ----------------------------------------------------------------------------------------
def build_pre(Xf, poly=False):
    cats = [c for c in CAT_COLS if c in Xf.columns]
    nums = [c for c in Xf.columns if c not in cats]
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if poly:
        steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    return ColumnTransformer(
        [("num", Pipeline(steps), nums),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("oh", OneHotEncoder(handle_unknown="ignore"))]), cats)],
        sparse_threshold=0)


# name -> (estimator factory, polynomial?, engineered features?, target type)
# FINAL = optimized Random Forest chosen by grouped grid search in the notebook (Step 14)
FINAL = "Random Forest (optimized, final)"
CONFIGS = {
    FINAL: (lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=1, max_features=0.1,
                                          random_state=SEED, n_jobs=-1), False, False, "logq"),
    "Random Forest (default)":
        (lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1), False, False, "logq"),
    "Polynomial Regression (alpha=100, degree 2)":
        (lambda: Ridge(alpha=100.0), True, False, "logq"),
    "Multiple Linear Regression (baseline)":
        (lambda: LinearRegression(), False, False, "logq"),
    "Random Forest (regularised + physics features)":
        (lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                       random_state=SEED, n_jobs=-1), False, True, "frac"),
}
SHORT = {FINAL: "RF optimized (final)", "Random Forest (default)": "RF default",
         "Polynomial Regression (alpha=100, degree 2)": "Polynomial (α=100)",
         "Multiple Linear Regression (baseline)": "MLR baseline",
         "Random Forest (regularised + physics features)": "RF regularised + physics"}


def arrays(df):
    y = df[TARGET].values.astype(float)
    C0 = df[C0_COL].values.astype(float)
    D = df[DOSE_COL].values.astype(float)
    frac = np.clip((C0 - df[CE_COL].values.astype(float)) / C0, 0, 1)
    return y, C0, D, frac


def oof_predict(df, cfg_name, mode):
    """Out-of-fold predictions in mg/g. mode: 'series' (GroupKFold-5) or 'adsorbent' (leave-one-adsorbent-out)."""
    make, poly, eng, tgt = CONFIGS[cfg_name]
    X = split_xy(df)
    Xf = add_eng(X) if eng else X
    y, C0, D, frac = arrays(df)
    series = df[ADS_COL].astype(str) + "|" + df["Pollutant"].astype(str) + "|" + df["Wastewater type"].astype(str)
    if mode == "series":
        splitter, grp = GroupKFold(n_splits=5), series
    else:
        splitter, grp = LeaveOneGroupOut(), df[ADS_COL]
    P = np.zeros(len(y))
    fold_r2 = []
    for a, b in splitter.split(Xf, y, grp):
        m = Pipeline([("pre", build_pre(Xf, poly)), ("model", make())])
        m.fit(Xf.iloc[a], np.log1p(y[a]) if tgt == "logq" else frac[a])
        p = m.predict(Xf.iloc[b])
        q = np.expm1(p) if tgt == "logq" else np.clip(p, 0, 1) * C0[b] / D[b]
        P[b] = np.clip(q, 0, C0[b] / D[b])      # mass balance: 0 <= q <= C0/D
        fold_r2.append(r2_score(y[b], P[b]))
    return P, fold_r2


def summarize(y, P, fold_r2):
    return {"Pooled R²": r2_score(y, P),
            "Fold-mean R²": float(np.mean(fold_r2)),
            "Fold-std R²": float(np.std(fold_r2, ddof=1)),
            "Log-scale R²": r2_score(np.log1p(y), np.log1p(P)),
            "RMSE (mg/g)": mean_squared_error(y, P) ** 0.5,
            "MAE (mg/g)": mean_absolute_error(y, P),
            "Worst-fold R²": float(np.min(fold_r2))}


@st.cache_data(show_spinner="Validating the model with grouped cross-validation (one-off, ~30 s)...")
def cv_final(df):
    P, fr = oof_predict(df, FINAL, "series")
    return P, summarize(df[TARGET].values, P, fr)


@st.cache_data(show_spinner="Running the model comparison (about a minute)...")
def compare_models(df, mode):
    rows = []
    y = df[TARGET].values
    for name in CONFIGS:
        P, fr = oof_predict(df, name, mode)
        rows.append({"Model": name, **summarize(y, P, fr)})
    return pd.DataFrame(rows).set_index("Model")


@st.cache_resource(show_spinner="Training the final model...")
def train_final(df):
    make, poly, eng, tgt = CONFIGS[FINAL]
    X = split_xy(df)
    y = df[TARGET].values.astype(float)
    m = Pipeline([("pre", build_pre(X, poly)), ("model", make())])
    m.fit(X, np.log1p(y))                       # trained on ln(1+q)
    return m


@st.cache_data(show_spinner="Running the hold-out test...")
def holdout(df):
    """Same 80/20 grouped split as the notebook (Step 8): whole series are held out."""
    from sklearn.model_selection import GroupShuffleSplit
    X = split_xy(df)
    y = df[TARGET].values.astype(float)
    series = df[ADS_COL].astype(str) + "|" + df["Pollutant"].astype(str) + "|" + df["Wastewater type"].astype(str)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, series))
    C0 = df[C0_COL].values.astype(float); D = df[DOSE_COL].values.astype(float)
    out = {}
    for name in (FINAL, "Random Forest (default)"):
        make, poly, _, _ = CONFIGS[name]
        m = Pipeline([("pre", build_pre(X, poly)), ("model", make())]).fit(X.iloc[tr], np.log1p(y[tr]))
        p = np.clip(np.expm1(m.predict(X.iloc[te])), 0, C0[te] / D[te])
        out[name] = {"R²": r2_score(y[te], p), "RMSE (mg/g)": mean_squared_error(y[te], p) ** 0.5,
                     "MAE (mg/g)": mean_absolute_error(y[te], p)}
    return pd.DataFrame(out).T, len(tr), len(te)


def predict_one(model, base_cols, values_list):
    """Returns removal fraction, q, Ce, q 10th/90th pct over trees, f 10th/90th pct."""
    row = pd.DataFrame(values_list)[base_cols]
    pre, rf = model.named_steps["pre"], model.named_steps["model"]
    Xt = pre.transform(row)
    C0 = row[C0_COL].values.astype(float)
    D = row[DOSE_COL].values.astype(float)
    cap = C0 / D                                                   # q can never exceed C0/D
    q = np.clip(np.expm1(rf.predict(Xt)), 0, cap)
    f = q * D / C0
    q_trees = np.array([np.clip(np.expm1(t.predict(Xt)), 0, cap) for t in rf.estimators_])
    q10, q90 = np.percentile(q_trees, 10, axis=0), np.percentile(q_trees, 90, axis=0)
    return f, q, C0 * (1 - f), q10, q90, q10 * D / C0, q90 * D / C0


def describe_trend(x, f, q, name):
    """Turn a sweep into one plain sentence about removal % and capacity."""
    def one(y, what, unit):
        rng = y.max() - y.min()
        if rng < 0.03 * max(abs(y).max(), 1e-9):
            return f"{what} stays almost flat"
        i = int(np.argmax(y))
        n = len(y)
        if 0.12 * n < i < 0.88 * n and (y[i] - y[0]) > 0.1 * rng and (y[i] - y[-1]) > 0.1 * rng:
            return f"{what} peaks near {x[i]:.3g} (about {y[i]:.3g} {unit})"
        return f"{what} {'rises' if y[-1] > y[0] else 'falls'} from {y[0]:.3g} to {y[-1]:.3g} {unit}"
    return f"{one(f * 100, 'removal', '%')}; {one(q, 'capacity q', 'mg/g')}"


# ----------------------------------------------------------------------------------------
# PAGE
# ----------------------------------------------------------------------------------------

st.set_page_config(page_title="Adsorption Capacity Predictor", page_icon="🧪", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root{--navy:#0b2239;--navy2:#123a5e;--teal:#14b8a6;--amber:#f59e0b;--ink:#e6f1fb;}
.block-container{padding-top:1.4rem;max-width:1250px;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif !important;letter-spacing:-.01em;}
h2{border-left:6px solid var(--teal);padding-left:.6rem;margin-top:2rem !important;}
code,.mono{font-family:'JetBrains Mono',monospace !important;}

.hero{position:relative;overflow:hidden;border-radius:18px;padding:2rem 2.2rem 1.6rem;color:var(--ink);
  background:
   linear-gradient(rgba(20,184,166,.07) 1px,transparent 1px) 0 0/28px 28px,
   linear-gradient(90deg,rgba(20,184,166,.07) 1px,transparent 1px) 0 0/28px 28px,
   linear-gradient(135deg,#0b2239 0%,#123a5e 60%,#0e5a63 100%);
  box-shadow:0 10px 30px rgba(11,34,57,.35);}
.hero .tag{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#7ee7da;letter-spacing:.14em;text-transform:uppercase;}
.hero h1{font-size:2.5rem;line-height:1.1;margin:.35rem 0 .5rem;color:#fff;font-weight:700;}
.hero h1 span{color:var(--amber);}
.hero p.sub{font-size:1.05rem;max-width:760px;color:#cfe3f5;margin:0 0 1rem;}
.hero .eq{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:.95rem;background:rgba(0,0,0,.28);
  border:1px solid rgba(126,231,218,.35);padding:.45rem .8rem;border-radius:8px;color:#7ee7da;margin:0 .5rem .5rem 0;}
.hero .by{margin-top:.9rem;font-size:.85rem;color:#a9c7e2;border-top:1px dashed rgba(255,255,255,.25);padding-top:.7rem;}
.hero .by b{color:#fff;}

.flow{display:flex;align-items:center;gap:.4rem;margin:1.1rem 0 .2rem;flex-wrap:wrap;}
.node{background:rgba(255,255,255,.08);border:1px solid rgba(126,231,218,.45);border-radius:10px;padding:.5rem .8rem;
  font-size:.85rem;color:#fff;min-width:150px;}
.node small{display:block;color:#9fe9df;font-family:'JetBrains Mono',monospace;font-size:.72rem;}
.arrow{color:var(--amber);font-size:1.4rem;font-weight:700;}
.bubble{display:inline-block;width:8px;height:8px;border-radius:50%;background:#7ee7da;margin-left:3px;
  animation:rise 1.8s infinite ease-in;opacity:.0;}
.bubble:nth-child(2){animation-delay:.4s}.bubble:nth-child(3){animation-delay:.8s}
@keyframes rise{0%{transform:translateY(6px);opacity:0}40%{opacity:.9}100%{transform:translateY(-8px);opacity:0}}

.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:1rem 0 .4rem;}
.step{border-radius:14px;padding:.9rem 1rem;border:1px solid rgba(20,184,166,.35);background:rgba(20,184,166,.07);}
.step .n{font-family:'JetBrains Mono',monospace;color:var(--teal);font-weight:600;font-size:.8rem;}
.step h4{margin:.15rem 0 .25rem;font-family:'Space Grotesk',sans-serif;font-size:1.02rem;}
.step p{margin:0;font-size:.86rem;opacity:.85;}
@media(max-width:900px){.steps{grid-template-columns:repeat(2,1fr);}.hero h1{font-size:1.8rem;}}

[data-testid="stMetric"]{background:rgba(20,184,166,.08);border:1px solid rgba(20,184,166,.3);
  border-left:5px solid var(--teal);border-radius:10px;padding:.6rem .8rem;}
[data-testid="stMetricValue"]{font-family:'Space Grotesk',sans-serif;}
</style>
""", unsafe_allow_html=True)

# ---- data source ----
path = find_data_file()
upload = None
if path is None:
    st.warning("No Excel data file found next to app.py. Upload it to start the app.")
    upload = st.file_uploader("Upload the adsorption data (.xlsx)", type=["xlsx"])
    if upload is None:
        st.stop()
raw = load_raw(upload.getvalue() if upload is not None else path)
df, n_dup, n_neg = clean(raw)

needed = [TARGET, C0_COL, DOSE_COL, CE_COL, ADS_COL, "Pollutant", "Wastewater type"]
missing = [c for c in needed if c not in df.columns]
if missing:
    st.error(f"These required columns are missing from the data: {missing}. Found: {list(df.columns)}")
    st.stop()
if not ((df[C0_COL] > 0).all() and (df[DOSE_COL] > 0).all()):
    st.error("Initial concentration and dosage must be positive for the physics-based features.")
    st.stop()

X_base = split_xy(df)
base_cols = list(X_base.columns)
cats = [c for c in CAT_COLS if c in base_cols]
nums = [c for c in base_cols if c not in cats]
series_all = df[ADS_COL].astype(str) + "|" + df["Pollutant"].astype(str) + "|" + df["Wastewater type"].astype(str)

# which inputs belong to the adsorbent (constant for each adsorbent) and which are process conditions
nun = df.groupby(ADS_COL)[base_cols].nunique(dropna=False).max()
ads_level = [c for c in base_cols if nun[c] <= 1 and c not in (C0_COL, DOSE_COL)
             and c not in ("Pollutant", "Wastewater type")]
proc_cols = [c for c in base_cols if c not in ads_level]
ads_props = df.groupby(ADS_COL)[ads_level].first() if ads_level else pd.DataFrame(index=df[ADS_COL].unique())

model = train_final(df)

# ======================================================================================
# 1. INTRODUCTION
# ======================================================================================
st.markdown(f"""
<div class="hero">
  <div class="tag">Chemical Engineering · Machine Learning · Water Treatment</div>
  <h1>Adsorption Capacity <span>Predictor</span><br>for Pharmaceutical Pollutants</h1>
  <p class="sub">Predict how much drug a biochar adsorbent can pull out of water, then see <i>why</i> using
  mass balance, isotherms and surface chemistry. Built by a chemical engineering student, for chemical engineers.</p>
  <span class="eq">q = (C₀ − Cₑ) / D</span><span class="eq">Removal % = 100 (C₀ − Cₑ) / C₀</span>
  <div class="flow">
    <div class="node">Feed<small>C₀ [mg/L], pH, T</small></div><span class="arrow">➜</span>
    <div class="node">Batch adsorber<small>dose D [g/L], t, rpm <span class="bubble"></span><span class="bubble"></span><span class="bubble"></span></small></div><span class="arrow">➜</span>
    <div class="node">ML model (Random Forest)<small>predicts ln(1+q)</small></div><span class="arrow">➜</span>
    <div class="node">Effluent<small>Cₑ [mg/L], q [mg/g]</small></div>
  </div>
  <div class="by"><b>{AUTHOR}</b> · Reg. {REG_NO} · {INSTITUTE}<br>Course ML project · Stage 3: hosted application and engineering analysis</div>
</div>
<div class="steps">
  <div class="step"><div class="n">01 · INTRO</div><h4>Problem and features</h4><p>System boundary, mass balance and what the tool can and cannot do.</p></div>
  <div class="step"><div class="n">02 · INPUTS</div><h4>Process parameters</h4><p>Unit-labelled sliders: C₀, dose, pH, temperature, time and more.</p></div>
  <div class="step"><div class="n">03 · PREDICT</div><h4>Live prediction</h4><p>Removal %, capacity q, final Cₑ and an uncertainty band, instantly.</p></div>
  <div class="step"><div class="n">04 · ANALYSE</div><h4>Engineering analysis</h4><p>Parity, residuals, feature importance, sensitivity and written interpretation.</p></div>
</div>
""", unsafe_allow_html=True)

st.header("1. About this app")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        """
**The engineering problem.** Pharmaceutical residues (antibiotics, painkillers, etc.) pass through conventional
wastewater treatment. Adsorption on solid adsorbents is one way to remove them. To design a unit we need the
**adsorption capacity q (mg of drug per g of adsorbent)**. Measuring it for every adsorbent, drug, water and operating
condition takes a lot of lab work. This app predicts it in a fraction of a second.

**System boundary.** Batch (stirred-flask) adsorption in the liquid phase. Inputs are the starting solution, the
adsorbent and its properties, and the operating conditions. The output is the state at the end of the experiment.
The model does **not** cover fixed-bed columns, regeneration, or adsorbents and conditions outside the data.

**Mass balance behind everything:**  q = (C0 - Ce) / D   and   removal % = 100 (C0 - Ce) / C0
(C0 = initial concentration, Ce = final concentration in mg/L, D = adsorbent dose in g/L).

**Key features**
- Choose an adsorbent, pollutant, water type and operating conditions with unit-labelled sliders
- Live prediction of removal %, capacity q and final concentration Ce, with an uncertainty range
- Validation plots (parity, residuals), feature importance and sensitivity curves
- Written interpretation using adsorption principles (mass balance, isotherm, kinetics, surface chemistry)
        """
    )
with c2:
    m1, m2, m3 = st.columns(3)
    m1.metric("Data rows used", f"{len(df):,}")
    m2.metric("Adsorbents", df[ADS_COL].nunique())
    m3.metric("Pollutants", df["Pollutant"].nunique())
    m4, m5, m6 = st.columns(3)
    m4.metric("Experimental series", series_all.nunique())
    m5.metric("Model inputs", len(base_cols))
    m6.metric("Target", "q (mg/g)")
    st.markdown(
        f"""
**Data preparation (same as the notebook)**
- Raw rows: {len(raw):,}; duplicates removed: {n_dup}
- Negative capacities set to 0: {n_neg} (negative q is physically impossible, it is analytical noise)
- Outliers: unusual high capacities are **kept** if they satisfy the mass-balance limit q <= C0/D (see 4.1)
- **Final concentration Ce is not a model input.** Because q = (C0 - Ce)/D exactly, giving Ce would let the model
  calculate q instead of learning adsorption. Ce is only used to build the training target.
        """
    )

with st.expander("How the model works (short version)"):
    st.markdown(
        """
- **Model:** Random Forest (many decision trees, results averaged). Its settings were chosen by a **grouped grid search** (`max_features = 0.1`, `min_samples_leaf = 1`, 300 trees), tuned only on training series so the hold-out test stayed untouched.
- **Target:** the model learns ln(1 + q). Adsorption capacity is strongly right-skewed, and the log transform stops the few very large values from dominating training. Predictions are converted back to mg/g.
- **Physics guard-rail:** from the mass balance and Ce >= 0, q can never exceed C0/D. Predictions are capped at this limit, so the final concentration is never negative.
- **Validation:** 5-fold *grouped* cross-validation plus a hold-out of unseen series. All rows from one experiment (same adsorbent + pollutant + water) stay together, so scores are not inflated by near-duplicate rows.
        """
    )

# ======================================================================================
# 2. INPUTS  +  3. LIVE PREDICTION
# ======================================================================================
st.header("2. Enter process parameters")


def num_input(col, default, key, box):
    s = df[col].dropna()
    lo, hi = float(s.min()), float(s.max())
    lab = label(col)
    if lo == hi:
        box.markdown(f"**{lab}:** {lo:g} (fixed in the data)")
        return lo
    default = float(np.clip(default, lo, hi))
    if (s % 1 == 0).all():
        return float(box.slider(lab, int(lo), int(hi), int(round(default)), step=1, key=key,
                                help=f"Range in data: {lo:g} to {hi:g}"))
    step = float(f"{(hi - lo) / 200:.2g}") or 0.01
    return float(box.slider(lab, lo, hi, default, step=step, format="%.4g", key=key,
                            help=f"Range in data: {lo:g} to {hi:g}"))


sel1, sel2, sel3 = st.columns(3)
adsorbent = sel1.selectbox("Adsorbent material", sorted(df[ADS_COL].astype(str).unique()),
                           help="Selecting an adsorbent fills in its measured properties.")
ads_df = df[df[ADS_COL].astype(str) == adsorbent]
pol_opts = sorted(df["Pollutant"].astype(str).unique())
pol_def = ads_df["Pollutant"].astype(str).mode().iloc[0]
pollutant = sel2.selectbox("Pharmaceutical pollutant", pol_opts, index=pol_opts.index(pol_def),
                           key=f"pol|{adsorbent}")
ww_opts = sorted(df["Wastewater type"].astype(str).unique())
_wsub = ads_df[ads_df["Pollutant"].astype(str) == pollutant]
ww_def = (_wsub if not _wsub.empty else ads_df)["Wastewater type"].astype(str).mode().iloc[0]
wastewater = sel3.selectbox("Water / wastewater type", ww_opts, index=ww_opts.index(ww_def),
                            key=f"ww|{adsorbent}|{pollutant}")

# defaults from the nearest matching experiments
sub = df[(df[ADS_COL].astype(str) == adsorbent) & (df["Pollutant"].astype(str) == pollutant)]
if sub.empty:
    sub = df[df[ADS_COL].astype(str) == adsorbent]
tag = f"{adsorbent}|{pollutant}|{wastewater}"

values = {"Pollutant": pollutant, "Wastewater type": wastewater}
proc_num = [c for c in proc_cols if c in nums]
proc_cat = [c for c in proc_cols if c in cats and c not in ("Pollutant", "Wastewater type")]

st.subheader("Operating conditions")
cols = st.columns(3)
i = 0
for c in proc_num:
    values[c] = num_input(c, sub[c].median(), f"{c}|{tag}", cols[i % 3])
    i += 1
for c in proc_cat:
    opts = sorted(df[c].astype(str).unique())
    dflt = sub[c].astype(str).mode().iloc[0] if not sub.empty else opts[0]
    values[c] = cols[i % 3].selectbox(c, opts, index=opts.index(dflt), key=f"{c}|{tag}")
    i += 1

changed_props = False
if ads_level:
    with st.expander(f"Adsorbent properties for {adsorbent} (filled automatically; open to edit)"):
        st.caption("These are measured properties of the selected adsorbent. Editing them describes a "
                   "different material, which the model has not been validated for (see section 4.6).")
        pcols = st.columns(3)
        for j, c in enumerate(ads_level):
            base_val = ads_props.loc[adsorbent, c]
            if c in cats:
                opts = sorted(df[c].astype(str).unique())
                values[c] = pcols[j % 3].selectbox(c, opts, index=opts.index(str(base_val)), key=f"{c}|{adsorbent}")
                changed_props |= values[c] != str(base_val)
            else:
                values[c] = num_input(c, base_val, f"{c}|{adsorbent}", pcols[j % 3])
                changed_props |= not np.isclose(values[c], float(base_val), rtol=1e-6, atol=1e-9)

st.header("3. Live model prediction")
f, q, ce, q10, q90, f10, f90 = predict_one(model, base_cols, [values])
f, q, ce, q10, q90, f10, f90 = (a[0] for a in (f, q, ce, q10, q90, f10, f90))
C0v, Dv = values[C0_COL], values[DOSE_COL]

r1, r2, r3, r4 = st.columns(4)
r1.metric("Predicted removal", f"{f * 100:.1f} %", help="100 x (C0 - Ce) / C0")
r2.metric("Predicted capacity q", f"{q:.2f} mg/g", help="q = removal fraction x C0 / D")
r3.metric("Predicted final conc. Ce", f"{ce:.3g} mg/L", help="Ce = C0 (1 - removal fraction)")
r4.metric("Likely range of q (10-90 %)", f"{q10:.2f} to {q90:.2f} mg/g",
          help="Spread between the individual trees of the forest. It shows model disagreement, not a statistical confidence interval.")

st.caption(f"Check: (C0 - Ce) / D = ({C0v:.4g} - {ce:.3g}) / {Dv:.4g} = {(C0v - ce) / Dv:.2f} mg/g, "
           f"which equals the predicted q, so the prediction obeys the mass balance.")

seen_series = tag in set(series_all)
seen_ads_pol = ((df[ADS_COL].astype(str) == adsorbent) & (df["Pollutant"].astype(str) == pollutant)).any()
if changed_props:
    st.error("You edited the adsorbent properties. The model was never tested on unseen adsorbents (the "
             "leave-one-adsorbent-out test in section 4 shows weak accuracy), so treat this number as a rough guess.")
elif seen_series:
    st.success("This adsorbent + pollutant + water combination is in the training data. The prediction is "
               "interpolating between real experiments (most reliable case).")
elif seen_ads_pol:
    st.info("This adsorbent and pollutant were measured, but not in this water type. Moderate confidence.")
else:
    st.warning("This combination of adsorbent, pollutant and water was not measured. The model is combining "
               "knowledge from other systems. Use as an estimate only.")

# ======================================================================================
# 4. ENGINEERING ANALYSIS
# ======================================================================================
st.header("4. Engineering analysis and interpretation")

P_cv, M_cv = cv_final(df)
y_all = df[TARGET].values

st.subheader("4.1 Data quality: outliers and skewness")
from scipy.stats import skew
qv = df[TARGET]
Q1, Q3 = qv.quantile([.25, .75]); IQR = Q3 - Q1
upper = Q3 + 1.5 * IQR
is_out = (qv > upper) | (qv < Q1 - 1.5 * IQR)
bound = df[C0_COL] / df[DOSE_COL]
n_viol = int((qv[is_out] > bound[is_out] + 1e-9).sum())
o1, o2, o3, o4 = st.columns(4)
o1.metric("IQR outliers", f"{int(is_out.sum())} ({100 * is_out.mean():.1f} %)")
o2.metric("Outliers breaking q <= C0/D", n_viol)
o3.metric("Skewness of q", f"{skew(qv):.2f}")
o4.metric("Skewness of ln(1+q)", f"{skew(np.log1p(qv)):.2f}")
g1, g2 = st.columns(2)
for col_, vals_, ttl_ in ((g1, qv, "Capacity q (mg/g)"), (g2, np.log1p(qv), "ln(1 + q)")):
    with col_:
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        ax.hist(vals_, bins=50, color="#2b6cb0", alpha=.8)
        ax.set(title=f"{ttl_}, skew = {skew(vals_):.2f}", ylabel="Count")
        ax.grid(alpha=.3)
        show(fig)
st.markdown(
    f"**Interpretation.** The IQR rule flags {int(is_out.sum())} points above {upper:.0f} mg/g, but an unusual value is only an "
    f"error if it is physically impossible. From the mass balance with Ce >= 0, q cannot exceed C0/D, and "
    f"{'none of the outliers break this limit, so they are real high-loading experiments and are kept' if n_viol == 0 else f'{n_viol} of them break it, so they need checking'}. "
    f"Deleting them would remove exactly the high-loading behaviour the model must learn. The log transform cuts "
    f"skewness from {skew(qv):.2f} to {skew(np.log1p(qv)):.2f}, which justifies training on ln(1+q)."
)

st.subheader("4.2 How good is the model? (validation on unseen series)")
k = st.columns(5)
k[0].metric("Pooled R² (CV)", f"{M_cv['Pooled R²']:.3f}")
k[1].metric("Fold-mean R² ± std", f"{M_cv['Fold-mean R²']:.3f} ± {M_cv['Fold-std R²']:.3f}")
k[2].metric("Log-scale R²", f"{M_cv['Log-scale R²']:.3f}")
k[3].metric("RMSE (mg/g)", f"{M_cv['RMSE (mg/g)']:.1f}")
k[4].metric("MAE (mg/g)", f"{M_cv['MAE (mg/g)']:.1f}")
ho, n_tr_ho, n_te_ho = holdout(df)
hf = ho.loc[FINAL]
st.markdown(f"**Independent hold-out check** ({n_te_ho} rows from series never used in training): "
            f"R² = **{hf['R²']:.3f}**, RMSE = **{hf['RMSE (mg/g)']:.1f} mg/g**, MAE = **{hf['MAE (mg/g)']:.1f} mg/g**.")
st.markdown(
    "Every point below was predicted by a model that **never saw that experimental series** during training. "
    "R² tells how much of the variation in q is explained. RMSE and MAE are typical errors in mg/g. "
    "A few very large capacities dominate RMSE and R² in mg/g, so the **log-scale R²** also checks small "
    "capacities. The ± value is the spread between folds: a large spread means accuracy depends on which series are left out."
)

p1, p2 = st.columns(2)
with p1:
    log_axes = st.checkbox("Log-log axes for the parity plot", value=False)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ex, pr = np.maximum(y_all, 1e-2), np.maximum(P_cv, 1e-2)
    ax.scatter(ex if log_axes else y_all, pr if log_axes else P_cv, s=12, alpha=.45, color="#2f855a")
    hi_ = max(y_all.max(), P_cv.max()) * 1.05
    lo_ = 1e-2 if log_axes else 0
    ax.plot([lo_, hi_], [lo_, hi_], "k--", lw=1, label="Perfect prediction")
    if log_axes:
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="Experimental q (mg/g)", ylabel="Predicted q (mg/g)", xlim=(lo_, hi_), ylim=(lo_, hi_),
           title=f"Parity plot (CV)   R² = {M_cv['Pooled R²']:.3f}")
    ax.grid(alpha=.3); ax.legend()
    show(fig)
with p2:
    res = y_all - P_cv
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(P_cv, res, s=12, alpha=.45, color="#c05621")
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set(xlabel="Predicted q (mg/g)", ylabel="Residual: experimental - predicted (mg/g)",
           title="Residual plot (CV)")
    ax.grid(alpha=.3)
    show(fig)

hi_cut = np.percentile(y_all, 75)
bias_hi = res[y_all >= hi_cut].mean()
very_hi = y_all >= 250
bias_vhi = res[very_hi].mean() if very_hi.any() else float("nan")
st.markdown(
    f"**Reading the plots.** Points on the dashed line are perfect. Residuals should scatter evenly around zero. "
    f"Here the mean residual is {res.mean():.2f} mg/g overall and {bias_hi:.2f} mg/g for the top 25 % of capacities "
    f"({'the model under-predicts the best-performing systems, typical of tree models that average and cannot reach extremes' if bias_hi > 0 else 'no strong under-prediction of the highest capacities'}). "
    f"{'For capacities above 250 mg/g the mean residual is %.1f mg/g (%d points): few training points exist there and the log back-transform biases predictions low. ' % (bias_vhi, int(very_hi.sum())) if very_hi.any() else ''}"
    f"A fan shape (residuals growing with predicted q) means errors are roughly proportional to the size of q, "
    f"which is expected for concentration-driven processes."
)

# ---- feature importance ----
st.subheader("4.3 Which inputs drive the prediction? (feature importance)")
rf = model.named_steps["model"]
pre = model.named_steps["pre"]
fnames = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
orig = []
for n in fnames:
    hit = next((c for c in cats if n.startswith(c + "_")), None)
    orig.append(hit or n)
imp = pd.Series(rf.feature_importances_, index=orig).groupby(level=0).sum().sort_values(ascending=False)
top = imp.head(12)[::-1]
eng_names = {"ln_dose", "ln_C0", "C0_over_D", "ln_C0_over_D"}


def kind(c):
    if c in eng_names:
        return "#6b46c1"       # physics-based
    if c in ads_level:
        return "#2b6cb0"       # adsorbent property
    return "#2f855a"           # process / water chemistry


fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh([label(c) if c in base_cols else c for c in top.index], top.values, color=[kind(c) for c in top.index])
ax.set_xlabel("Importance (share of total variance reduction)")
ax.set_title("Top inputs of the Random Forest")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2b6cb0", label="Adsorbent property"),
                   Patch(color="#2f855a", label="Process / water")], loc="lower right")
ax.grid(alpha=.3, axis="x")
show(fig)

grp_share = {"Adsorbent properties": imp[[c for c in imp.index if c in ads_level]].sum(),
             "Other process / water inputs": imp[[c for c in imp.index if c not in eng_names and c not in ads_level]].sum()}
top3 = ", ".join(f"**{c}** ({v * 100:.0f} %)" for c, v in imp.head(3).items())
st.markdown(
    f"**Interpretation.** The three most influential inputs are {top3}. By group: "
    + "; ".join(f"{k_.lower()} {v * 100:.0f} %" for k_, v in grp_share.items()) + ". "
    "This matches adsorption theory: the driving force (C0) and the amount of adsorbent (D) set how much "
    "pollutant can be removed per gram, while adsorbent properties set how many sites exist and how strongly "
    "they bind the drug. **Caution:** impurity importance can favour variables with many distinct values, and "
    "each adsorbent has one fixed set of properties, so those properties partly act as an ID for the material. "
    "Importance shows what the model uses, not proof of cause."
)

# ---- sensitivity ----
st.subheader("4.4 Sensitivity trends: what happens if one input changes?")
st.caption("All other inputs stay at the values you chose above. The dashed line marks your current value.")
sens_vars = [c for c in proc_num if df[c].nunique() > 1]
if sens_vars:
    default_i = sens_vars.index(DOSE_COL) if DOSE_COL in sens_vars else 0
    var = st.selectbox("Input to vary", sens_vars, index=default_i, format_func=label)
    lo_v, hi_v = float(df[var].min()), float(df[var].max())
    grid = np.linspace(lo_v, hi_v, 40)
    fs, qs, _, qlo, qhi, _, _ = predict_one(model, base_cols, [{**values, var: float(g)} for g in grid])
    cur = values[var]
    s1, s2 = st.columns(2)
    with s1:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.plot(grid, fs * 100, color="#2b6cb0", lw=2)
        ax.axvline(cur, color="gray", ls="--")
        ax.set(xlabel=label(var), ylabel="Predicted removal (%)", title="Removal vs " + var)
        ax.grid(alpha=.3)
        show(fig)
    with s2:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.plot(grid, qs, color="#c05621", lw=2)
        ax.fill_between(grid, qlo, qhi, color="#c05621", alpha=.15, label="10-90 % of trees")
        ax.axvline(cur, color="gray", ls="--")
        ax.set(xlabel=label(var), ylabel="Predicted capacity q (mg/g)", title="Capacity vs " + var)
        ax.grid(alpha=.3); ax.legend()
        show(fig)
    st.markdown(f"**Model trend:** {describe_trend(grid, fs, qs, var)}.")
    st.markdown(f"**Why (chemical engineering view):** {explain(var)}")

    # trend table for all process variables
    with st.expander("Trend summary for every operating variable (at your current conditions)"):
        rows = []
        for v in sens_vars:
            g = np.linspace(float(df[v].min()), float(df[v].max()), 30)
            fv, qv, *_ = predict_one(model, base_cols, [{**values, v: float(x)} for x in g])
            rows.append({"Variable": label(v), "Model trend": describe_trend(g, fv, qv, v), "Why": explain(v)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---- physics check ----
st.subheader("4.5 Physics consistency check: does q follow the mass balance?")
dgrid = np.linspace(float(df[DOSE_COL].min()), float(df[DOSE_COL].max()), 30)
fd, qd, *_ = predict_one(model, base_cols, [{**values, DOSE_COL: float(x)} for x in dgrid])
ok = qd > 0
if ok.sum() > 5 and len(np.unique(dgrid)) > 1:
    slope = np.polyfit(np.log(dgrid[ok]), np.log(qd[ok]), 1)[0]
    st.metric("Slope of ln q vs ln D (model)", f"{slope:.2f}")
    if slope > -0.05:
        msg = "The slope is close to 0: capacity barely changes with dose, so extra adsorbent is not helping per gram."
    elif slope > -0.95:
        msg = ("The slope is between -1 and 0. For a fixed removal fraction q would follow 1/D (slope -1). "
               "Here removal improves as dose goes up, so q falls more slowly than 1/D, "
               "which is physically sensible (more sites, but each is used less).")
    else:
        msg = ("The slope is about -1, meaning removal % is nearly constant with dose (the system is already "
               "near full removal or fully limited by something else), so q simply falls as 1/D.")
    st.markdown(msg)


# ---- isotherm fitting on the model's C0 sweep ----
st.subheader("4.5b Equilibrium isotherm fit (Langmuir and Freundlich)")
st.caption("The model is swept over the measured C0 range at your conditions, and the predicted (Ce, qe) "
           "points are fitted with the two classic isotherms. This turns the ML output into design constants.")
from scipy.optimize import curve_fit
c0g = np.linspace(max(float(df[C0_COL].min()), 1e-6), float(df[C0_COL].max()), 40)
_, qe_i, ce_i, *_ = predict_one(model, base_cols, [{**values, C0_COL: float(x)} for x in c0g])
m_ = (ce_i > 1e-9) & (qe_i > 1e-9)
ce_i, qe_i = ce_i[m_], qe_i[m_]
iso_rows, fits = [], {}
def _lang(c, qm, kl): return qm * kl * c / (1 + kl * c)
def _freu(c, kf, n): return kf * c ** (1 / n)
def _r2(y, p): return 1 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
if len(ce_i) >= 5:
    try:
        (qm, kl), _ = curve_fit(_lang, ce_i, qe_i, p0=[qe_i.max() * 1.2, 1 / max(np.median(ce_i), 1e-6)],
                                bounds=([0, 0], [np.inf, np.inf]), maxfev=20000)
        fits["Langmuir"] = (_lang, (qm, kl))
        RL = 1 / (1 + kl * values[C0_COL])
        iso_rows.append({"Model": "Langmuir  q = qmax·KL·Ce/(1+KL·Ce)",
                         "Constants": f"qmax = {qm:.3g} mg/g, KL = {kl:.3g} L/mg",
                         "R²": _r2(qe_i, _lang(ce_i, qm, kl)),
                         "Indicator": f"RL = {RL:.3f} at your C0 ("
                                      + ("favourable" if 0 < RL < 1 else "unfavourable/linear") + ")"})
    except Exception:
        pass
    try:
        (kf, nf), _ = curve_fit(_freu, ce_i, qe_i, p0=[max(qe_i.mean(), 1e-3), 2],
                                bounds=([0, 0.1], [np.inf, 50]), maxfev=20000)
        fits["Freundlich"] = (_freu, (kf, nf))
        iso_rows.append({"Model": "Freundlich  q = KF·Ce^(1/n)",
                         "Constants": f"KF = {kf:.3g} (mg/g)(L/mg)^(1/n), n = {nf:.2f}",
                         "R²": _r2(qe_i, _freu(ce_i, kf, nf)),
                         "Indicator": "1/n = %.2f (%s)" % (1 / nf, "favourable, heterogeneous surface"
                                                            if nf > 1 else "unfavourable / cooperative")})
    except Exception:
        pass
if fits:
    i1, i2 = st.columns([1.1, 1])
    with i1:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        ax.scatter(ce_i, qe_i, s=14, color="#2d3748", label="Model (Ce, qe)")
        cc = np.linspace(ce_i.min(), ce_i.max(), 200)
        for (nm, (fn, pr)), colr in zip(fits.items(), ["#2b6cb0", "#c05621"]):
            ax.plot(cc, fn(cc, *pr), color=colr, lw=2, label=nm)
        ax.set(xlabel="Ce (mg/L)", ylabel="qe (mg/g)", title="Predicted equilibrium isotherm")
        ax.grid(alpha=.3); ax.legend()
        show(fig)
    with i2:
        st.dataframe(pd.DataFrame(iso_rows).round(3), hide_index=True, width="stretch")
        st.markdown("Langmuir assumes monolayer coverage on identical sites; Freundlich describes a heterogeneous "
                    "surface. RL between 0 and 1 and n > 1 both indicate favourable adsorption. The better R² "
                    "suggests which picture fits this system at your conditions.")
else:
    st.info("Not enough non-zero equilibrium points to fit isotherms at these conditions.")

# ---- batch design calculator ----
st.subheader("4.5c Batch adsorber design: dose for a discharge limit")
st.caption("Solves the batch mass balance with the model: find the smallest dose D for which predicted Ce "
           "meets your target, then size the adsorbent mass and cost for your batch volume.")
d1, d2, d3, d4 = st.columns(4)
ce_target = d1.number_input("Target Ce (mg/L)", min_value=0.0,
                            value=float(round(values[C0_COL] * 0.1, 4)), format="%.4g")
vol_L = d2.number_input("Batch volume (m³)", min_value=0.001, value=1.0) * 1000
price = d3.number_input("Adsorbent price (USD/kg)", min_value=0.0, value=2.0)
regen = d4.number_input("Reuse cycles", min_value=1, value=1, step=1,
                        help="Number of regeneration cycles before replacement; divides adsorbent cost.")
dg = np.linspace(float(df[DOSE_COL].min()), float(df[DOSE_COL].max()), 60)
fdd, qdd, cedd, *_ = predict_one(model, base_cols, [{**values, DOSE_COL: float(x)} for x in dg])
okd = np.where(cedd <= ce_target)[0]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(dg, cedd, color="#2b6cb0", lw=2, label="Predicted Ce")
ax.axhline(ce_target, color="#c53030", ls="--", label="Target Ce")
ax.set(xlabel=label(DOSE_COL), ylabel="Ce (mg/L)", title="Operating line: final concentration vs dose")
ax.grid(alpha=.3); ax.legend()
if len(okd):
    Dreq = dg[okd[0]]
    ax.axvline(Dreq, color="#2f855a", ls=":")
    show(fig)
    mass_kg = Dreq * vol_L / 1000
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Required dose", f"{Dreq:.3g} g/L")
    e2.metric("Adsorbent mass", f"{mass_kg:.3g} kg")
    e3.metric("Pollutant removed", f"{(values[C0_COL] - cedd[okd[0]]) * vol_L / 1e6:.3g} kg")
    e4.metric("Adsorbent cost", f"{mass_kg * price / regen:.3g} USD/batch",
              help=f"= {mass_kg * price / regen / (vol_L / 1000):.3g} USD per m³ treated")
    st.markdown(f"At D = {Dreq:.3g} g/L the predicted q is {qdd[okd[0]]:.3g} mg/g and removal is "
                f"{fdd[okd[0]] * 100:.1f} %. Single-stage batch contact is the least efficient arrangement; "
                "a two-stage countercurrent or a fixed-bed column usually needs less adsorbent for the same target.")
else:
    show(fig)
    st.warning(f"Even the highest dose in the data ({dg[-1]:.3g} g/L) gives Ce = {cedd[-1]:.3g} mg/L, above the "
               "target. Consider multi-stage contact, a column, or a different adsorbent / pH.")

# ---- model comparison ----
st.subheader("4.6 Why this model? Comparison and tuning")
st.markdown("Choosing a model needs evidence. The final model is compared with a multiple-linear-regression baseline, "
            "polynomial regression and a default Random Forest, all with the same grouped cross-validation.")
with st.expander("How the Random Forest was optimized (grouped grid search, from the notebook)"):
    st.markdown(
        """
Hyper-parameters were chosen by `GridSearchCV` with **grouped** folds on the training series only, so the hold-out series never influenced the choice.

| Parameter | Grid tried | Selected |
|---|---|---|
| `max_features` | 0.05, 0.1, 0.2, 0.3, 0.5, 1.0 | **0.1** (about 4 features per split) |
| `min_samples_leaf` | 1, 3, 5, 10 | **1** |
| `n_estimators` | fixed at 300 | 300 |

**Why it helps:** letting each split see only a few features makes the trees less alike, so their average has lower variance. This is why the tuned forest is more *stable* across experimental series than the default one. The default forest can look slightly better on one lucky hold-out split, which is why selection uses cross-validation, not a single split.
        """)
    st.dataframe(ho.round(3), width="stretch")
    st.caption("Hold-out test on unseen series (same split for both models).")
cc1, cc2 = st.columns(2)
run_cmp = cc1.button("Run model comparison (series split)")
run_loao = cc2.button("Run new-adsorbent stress test (leave-one-adsorbent-out)")
for flag, mode, title in ((run_cmp, "series", "Known adsorbents, new pollutant/water combinations"),
                          (run_loao, "adsorbent", "Completely new adsorbent")):
    if flag:
        tbl = compare_models(df, mode)
        st.markdown(f"**{title}**")
        st.dataframe(tbl.round(3), width="stretch")
        metric_plot = "Fold-mean R²" if mode == "series" else "Pooled R²"
        fig, ax = plt.subplots(figsize=(8, 3.4))
        names_ = [SHORT.get(n, n) for n in tbl.index]
        ax.barh(names_[::-1], tbl[metric_plot][::-1],
                xerr=(tbl["Fold-std R²"][::-1] if mode == "series" else None), capsize=3,
                color=["#2f855a" if n == FINAL else "#a0aec0" for n in tbl.index][::-1])
        ax.axvline(0, color="k", lw=1)
        ax.set(xlabel=f"{metric_plot} (cross-validated)" + (", error bar = std over folds" if mode == "series" else ""),
               title=title)
        ax.grid(alpha=.3, axis="x")
        show(fig)
        cols_ = [c_ for c_ in tbl.columns if c_ != "Fold-std R²"]
        best = {m_: (tbl[m_].idxmax() if "R²" in m_ else tbl[m_].idxmin()) for m_ in cols_ if m_ != "Worst-fold R²"}
        st.markdown("**Best model per metric:** " + "; ".join(f"{m_}: {SHORT.get(n_, n_)}" for m_, n_ in best.items())
                    + ". No model has to win every metric: choose by the metrics that matter for the use case "
                      "(error in mg/g and stability across folds).")
        if mode == "adsorbent":
            st.caption("Per-fold R² is not meaningful here because each fold contains only one adsorbent, so pooled R² is used.")
            st.markdown("A value near or below 0 means the model is no better than predicting the average. "
                        "With only a handful of adsorbents there are only a handful of different property sets, "
                        "so predicting a brand-new material is not reliable. Only more *different* adsorbents in the data can fix this.")
        else:
            st.markdown("Linear models cannot follow saturation (isotherm shape) or interactions between pH, dose and "
                        "concentration, and polynomial terms are unstable across series. Tree models capture these directly. "
                        "The optimized forest is chosen because of its accuracy **and** its smaller fold-to-fold spread.")

# ---- written interpretation ----
st.subheader("4.7 Summary of engineering interpretation")
prop_lines = "\n".join(f"- **{c}:** {explain(c)}" for c in ads_level)
st.markdown(
    f"""
**What the model learned, in adsorption terms**

1. **Mass balance as a guard-rail.** The model predicts ln(1+q) and the result is capped at C0/D, so Ce is never
   negative and (C0 - Ce)/D always equals q. The 1/D behaviour itself is learned from data, and section 4.5 checks it.
2. **Driving force and saturation.** Raising C0 increases q at first, then it flattens as the surface saturates
   (Langmuir-type behaviour). Removal % falls at high C0 because sites become limiting.
3. **Dose trade-off.** More adsorbent raises removal % but lowers q (mg/g). The design choice is a trade-off between
   cleaner water and how efficiently each gram is used (cost of adsorbent).
4. **Surface chemistry.** pH, water type and pollutant change charge, speciation and competition for sites, so the same
   adsorbent performs differently in ultrapure water and in real wastewater (other ions and organic matter compete).
5. **Adsorbent properties** (selected adsorbent: surface area, pore structure, composition, pyrolysis conditions) set
   the number and quality of binding sites:

{prop_lines if prop_lines else "- (no adsorbent-level inputs found in the data)"}

**Limits of the model (be honest about them)**
- Reliable for **known adsorbents** under **new pollutant / water / operating-condition combinations**
  (supported by grouped cross-validation).
- **Not reliable for a completely new adsorbent**: the stress test in 4.6 shows much lower accuracy.
- Random Forests cannot extrapolate. Predictions outside the data ranges (sliders are limited to those ranges) flatten out.
- The importance and trends show **association in the data**, not proof of mechanism. Lab experiments are needed to confirm it.
    """
)

st.divider()
st.caption("Model: grid-search-optimized Random Forest on ln(1+q), capped at C0/D | "
           "Validation: 5-fold grouped cross-validation | Built with Streamlit and scikit-learn")
