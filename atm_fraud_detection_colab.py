# =====================================================================
#  DS-505  FRAUD & SUSPICIOUS TRANSACTION DETECTION  -  SCENARIO 8: ATM WITHDRAWALS
#  Level 1 (Core)  +  Level 2 Option A (Streamlit dashboard)      Google Colab
#
#  Copy this WHOLE file into ONE Colab cell and press Run.
#  It builds the complete project folder (src/, tests/, notebooks/, data/, models/, reports/),
#  runs every experiment, creates the report PDF + ZIP, and opens the dashboard.
# =====================================================================


# =====================================================================
# SECTION 0 :  YOUR SETTINGS   <<<<<  ONLY EDIT THIS SECTION  >>>>>
# =====================================================================
STUDENT_NAME = "Your Name"          # shown on the report cover page
ROLL_NO      = "YOUR-ROLL-NO"       # used in the folder name  DS-505-project-<roll-no>
GIT_REPO_URL    = ""                # paste your repository link once you have created it
GIT_COMMIT_HASH = ""                # paste your final commit hash (git rev-parse HEAD)

# Public benchmark dataset (second experiment). Ask your instructor to approve it.
# Any format works:  "mlg-ulb/creditcardfraud"  or the full Kaggle URL.
DATASET_HANDLE = "mlg-ulb/creditcardfraud"
BENCHMARK_CSV  = "creditcard.csv"   # "" = largest CSV in the dataset
RUN_BENCHMARK  = True               # set False to skip the benchmark experiment
BENCHMARK_MAX_ROWS = 100000         # keeps every fraud row, samples normal rows (speed)

# Synthetic data (Scenario 8). Requirements: >= 20,000 rows, >= 100 accounts, fraud rate 1-3%
SEED           = 42
N_ACCOUNTS     = 1200
N_TRANSACTIONS = 30000
FRAUD_RATE     = 0.02

# Cost table in PKR (assumptions - explain and justify them in your report)
COST_MISSED_FRAUD = 25000    # a fraud that is approved
COST_MANUAL_REVIEW = 300     # an analyst reviews one transaction
COST_FALSE_BLOCK = 1500      # a genuine customer is blocked

LAUNCH_DASHBOARD = True      # set False to skip the dashboard


# =====================================================================
# SECTION 1 :  INSTALL REQUIRED LIBRARIES
# =====================================================================
import subprocess, sys

def pip_install(*packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])

pip_install("streamlit", "plotly", "kagglehub", "pytest", "reportlab")


# =====================================================================
# SECTION 2 :  IMPORTS + PROJECT FOLDER
# =====================================================================
import os, re, io, json, glob, time, shutil, zipfile, datetime, warnings, urllib.request
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.utils import resample
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
                             confusion_matrix, precision_recall_curve)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

WORKDIR = "/content" if os.path.exists("/content") else os.getcwd()
ROLL_SAFE = re.sub(r"[^A-Za-z0-9_-]+", "-", ROLL_NO.strip()) or "ROLLNO"
PROJECT = os.path.join(WORKDIR, f"DS-505-project-{ROLL_SAFE}")
DIRS = {name: os.path.join(PROJECT, name) for name in ("src", "tests", "notebooks", "data", "models", "reports")}
FIG_DIR = os.path.join(DIRS["reports"], "figures")
for folder in list(DIRS.values()) + [FIG_DIR]:
    os.makedirs(folder, exist_ok=True)

def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)

def show(frame, rows=30):
    """Pretty table in Colab, plain text elsewhere."""
    try:
        from IPython.display import display
        display(frame.head(rows))
    except Exception:
        print(frame.head(rows).to_string())

print("Project folder:", PROJECT)


# =====================================================================
# SECTION 3 :  WRITE THE SOURCE FILES  (src/, tests/)
#   The project is a real, reusable code base. The notebook below only runs it.
#   config.py        constants, columns, costs          features.py   feature engineering + Pipeline
#   generate_data.py seeded synthetic generator         rules.py      business rules (10 rules)
#   decision.py      Approve/Review/Block + costs       predict.py    scores a CSV -> decision + reason
#   dashboard.py     Streamlit app (Level 2, Option A)  test_cases.py shared rule test cases
#   tests/test_project.py   pytest unit tests
# =====================================================================
SRC = {}

SRC["config.py"] = r'''
"""Project-wide constants for the DS-505 ATM withdrawal fraud project (Scenario 8)."""

SEED = __SEED__
START_DATE = "2026-01-01"
N_DAYS = 90
N_ACCOUNTS = __N_ACCOUNTS__
N_TRANSACTIONS = __N_TRANSACTIONS__
TARGET_FRAUD_RATE = __FRAUD_RATE__
STEALTH_SHARE = 0.35          # share of fraud episodes that are made to look normal

# Cost table (PKR) used to choose the decision thresholds.
COSTS = {
    "missed_fraud": __C_MISS__,     # fraud that is approved: money lost
    "manual_review": __C_REVIEW__,  # an analyst checks one transaction
    "false_block": __C_BLOCK__,     # a genuine customer is blocked: harm / complaint
}

# City centres (latitude, longitude) and how many customers live there.
CITY_COORDS = {
    "Multan": (30.1575, 71.5249), "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011), "Islamabad": (33.6844, 73.0479),
    "Rawalpindi": (33.5651, 73.0169), "Faisalabad": (31.4504, 73.1350),
    "Peshawar": (34.0151, 71.5249), "Quetta": (30.1798, 66.9750),
    "Hyderabad": (25.3960, 68.3578), "Sialkot": (32.4945, 74.5229),
    "Bahawalpur": (29.3956, 71.6836), "Sukkur": (27.7052, 68.8574),
}
CITY_WEIGHTS = {
    "Multan": 14, "Lahore": 18, "Karachi": 20, "Islamabad": 8, "Rawalpindi": 7,
    "Faisalabad": 8, "Peshawar": 6, "Quetta": 3, "Hyderabad": 4, "Sialkot": 3,
    "Bahawalpur": 5, "Sukkur": 4,
}
BIG_CITIES = ("Karachi", "Lahore", "Islamabad", "Multan", "Faisalabad")
LOCATION_TYPES = ["Branch", "Mall", "Market", "Petrol Pump", "Roadside"]
LOCATION_WEIGHTS = [0.35, 0.20, 0.20, 0.10, 0.15]

TIER_LIMITS = {"Basic": 20000, "Standard": 25000, "Premium": 50000}     # max PKR per withdrawal
TIER_TYPICAL = {"Basic": 5000, "Standard": 8000, "Premium": 15000}      # typical PKR per withdrawal
TIER_WEIGHTS = {"Basic": 0.55, "Standard": 0.35, "Premium": 0.10}

LABEL = "is_fraud"
PATTERN_COLUMN = "fraud_pattern"
RAW_COLUMNS = [
    "transaction_id", "account_id", "timestamp", "amount", "atm_id", "atm_city",
    "atm_location_type", "atm_lat", "atm_lon", "is_other_bank_atm", "is_chip_transaction",
    "pin_retries", "account_tier", "account_home_city", "max_txn_limit", "balance_before",
]
# Columns a user must supply when scoring new transactions (transaction_id is optional).
REQUIRED_INPUT_COLUMNS = [c for c in RAW_COLUMNS if c not in ("transaction_id", "atm_id")]

# History-based features created by features.add_behaviour_features (past data only).
BEHAVIOUR_COLUMNS = [
    "minutes_since_prev", "distance_from_prev_km", "implied_speed_kmh", "txn_count_10min",
    "txn_count_1h", "max_withdrawals_24h", "amount_vs_avg_ratio", "amount_to_limit_ratio",
    "prior_txn_count", "is_home_city", "is_max_withdrawal",
]

NUMERIC_FEATURES = [
    "amount", "atm_lat", "atm_lon", "pin_retries", "max_txn_limit", "balance_before",
    "minutes_since_prev", "distance_from_prev_km", "implied_speed_kmh", "txn_count_10min",
    "txn_count_1h", "max_withdrawals_24h", "amount_vs_avg_ratio", "amount_to_limit_ratio",
    "prior_txn_count",
]
CATEGORICAL_FEATURES = ["atm_city", "atm_location_type", "account_tier", "account_home_city"]
BOOLEAN_FEATURES = ["is_other_bank_atm", "is_chip_transaction", "is_home_city", "is_max_withdrawal"]
TIME_FEATURES = ["timestamp"]
MODEL_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES + TIME_FEATURES

DECISIONS = ["Approve", "Review", "Block"]
'''

SRC["features.py"] = r'''
"""Feature engineering and the scikit-learn preprocessing pipeline.

Every history feature uses ONLY transactions that happened before (or at) the current one
for the same account, so no future information leaks into a prediction.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config

MAX_GAP_MINUTES = 7 * 24 * 60      # gap used for an account's first transaction
MAX_SPEED_KMH = 2000.0             # cap for the implied travel speed


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres between two points (works with arrays)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _seconds(timestamps):
    """Timestamps -> seconds since 2000-01-01 as floats (independent of pandas time units)."""
    return (pd.to_datetime(timestamps) - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy()


def add_behaviour_features(df):
    """Adds the history-based columns listed in config.BEHAVIOUR_COLUMNS.

    The result keeps the row order of the input.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["account_id", "timestamp", "_order"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    secs = _seconds(df["timestamp"])
    amount = df["amount"].to_numpy(dtype=float)
    lat = df["atm_lat"].to_numpy(dtype=float)
    lon = df["atm_lon"].to_numpy(dtype=float)
    limit = df["max_txn_limit"].to_numpy(dtype=float)
    is_max = amount >= 0.98 * limit

    minutes = np.full(n, float(MAX_GAP_MINUTES))
    distance = np.zeros(n)
    count10 = np.ones(n)
    count1h = np.ones(n)
    max24 = is_max.astype(float)
    ratio = np.ones(n)
    prior_n = np.zeros(n)

    codes = pd.factorize(df["account_id"])[0]
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends):
        t, a, flag = secs[s:e], amount[s:e], is_max[s:e].astype(float)
        k = e - s
        idx = np.arange(k)
        if k > 1:
            minutes[s + 1:e] = np.minimum(np.diff(t) / 60.0, MAX_GAP_MINUTES)
            distance[s + 1:e] = haversine_km(lat[s:e - 1], lon[s:e - 1], lat[s + 1:e], lon[s + 1:e])
        count10[s:e] = idx - np.searchsorted(t, t - 600, side="left") + 1
        count1h[s:e] = idx - np.searchsorted(t, t - 3600, side="left") + 1
        cum = np.r_[0.0, np.cumsum(flag)]
        left24 = np.searchsorted(t, t - 86400, side="left")
        max24[s:e] = cum[idx + 1] - cum[left24]
        prior_sum = np.cumsum(a) - a
        with np.errstate(divide="ignore", invalid="ignore"):
            prior_mean = np.where(idx > 0, prior_sum / np.maximum(idx, 1), np.nan)
            r = a / prior_mean
        ratio[s:e] = np.where(np.isfinite(r), np.minimum(r, 20.0), 1.0)
        prior_n[s:e] = idx

    gap_hours = np.maximum(minutes, 0.5) / 60.0
    df["minutes_since_prev"] = minutes
    df["distance_from_prev_km"] = distance
    df["implied_speed_kmh"] = np.minimum(distance / gap_hours, MAX_SPEED_KMH)
    df["txn_count_10min"] = count10
    df["txn_count_1h"] = count1h
    df["max_withdrawals_24h"] = max24
    df["amount_vs_avg_ratio"] = ratio
    df["amount_to_limit_ratio"] = amount / limit
    df["prior_txn_count"] = prior_n
    df["is_home_city"] = (df["atm_city"] == df["account_home_city"]).to_numpy()
    df["is_max_withdrawal"] = is_max
    df = df.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- pipeline parts
def bool_to_float(X):
    """Turns True/False (also 'true'/'false' text) columns into 0.0/1.0 floats."""
    frame = pd.DataFrame(X).copy()
    for col in frame.columns:
        series = frame[col]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            series = series.astype(str).str.strip().str.lower().map(
                {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0})
        frame[col] = pd.to_numeric(series, errors="coerce")
    return frame.fillna(0.0).to_numpy(dtype=float)


def to_clean_object(X):
    """Makes text columns plain objects with real NaN for missing values (imputer-friendly)."""
    frame = pd.DataFrame(X).astype(object)
    return frame.where(frame.notna(), np.nan)


class TimeFeatures(BaseEstimator, TransformerMixin):
    """Turns one timestamp column into cyclical hour, weekday, weekend and night features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        ts = pd.to_datetime(pd.DataFrame(X).iloc[:, 0])
        hour = ts.dt.hour + ts.dt.minute / 60.0
        dow = ts.dt.dayofweek
        return np.column_stack([
            np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
            dow.to_numpy(dtype=float), (dow >= 5).to_numpy(dtype=float),
            (ts.dt.hour < 6).to_numpy(dtype=float),
        ])

    def get_feature_names_out(self, input_features=None):
        return np.array(["hour_sin", "hour_cos", "day_of_week", "is_weekend", "is_night"])


def seconds_to_hour_features(X):
    """For the benchmark data: seconds-since-start -> cyclical hour of day (sin, cos)."""
    seconds = pd.DataFrame(X).iloc[:, 0].to_numpy(dtype=float)
    hour = (seconds // 3600) % 24
    return np.column_stack([np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)])


def build_preprocessor():
    """ColumnTransformer: impute + scale numbers, impute + one-hot text, cast booleans, time features."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("clean", FunctionTransformer(to_clean_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    boolean = FunctionTransformer(bool_to_float, feature_names_out="one-to-one")
    time = Pipeline([("time", TimeFeatures()), ("scale", StandardScaler())])
    return ColumnTransformer(
        [("num", numeric, config.NUMERIC_FEATURES), ("cat", categorical, config.CATEGORICAL_FEATURES),
         ("bool", boolean, config.BOOLEAN_FEATURES), ("time", time, config.TIME_FEATURES)],
        remainder="drop", verbose_feature_names_out=False)
'''

SRC["generate_data.py"] = r'''
"""Seeded generator of a synthetic ATM-withdrawal dataset (no real customer data).

Legitimate behaviour: customers withdraw typical amounts near home, sometimes travel, sometimes
withdraw the maximum or take 2-3 quick withdrawals. Fraud patterns (Scenario 8):
  impossible_travel      two ATMs too far apart for the time gap
  repeated_max           many maximum-limit withdrawals in a few hours
  rapid_sequence         4+ withdrawals within minutes at one ATM
  skimming_large_amount  unusually large withdrawal at an unfamiliar ATM (common pattern)
A share of every pattern is generated as a "stealth" case that looks normal, and some legitimate
cases (fast flights, quick max-withdrawals) look suspicious, so the task is not trivial.
"""
import numpy as np
import pandas as pd

import config
from features import haversine_km


def _round500(value):
    """Rounds PKR amounts to a multiple of 500 (ATM notes), minimum 500."""
    return np.maximum(500.0, np.round(np.asarray(value, dtype=float) / 500.0) * 500.0)


def build_atm_table(rng, atms_per_city=8):
    """Creates the list of ATMs with city, coordinates, location type and bank network."""
    rows = []
    for city, (lat, lon) in config.CITY_COORDS.items():
        count = atms_per_city + (4 if city in config.BIG_CITIES else 0)
        for _ in range(count):
            rows.append({
                "atm_id": f"ATM{len(rows) + 1:03d}", "atm_city": city,
                "atm_lat": round(lat + rng.normal(0, 0.03), 5), "atm_lon": round(lon + rng.normal(0, 0.03), 5),
                "atm_location_type": str(rng.choice(config.LOCATION_TYPES, p=config.LOCATION_WEIGHTS)),
                "is_other_bank_atm": bool(rng.random() < 0.30),
            })
    return pd.DataFrame(rows)


def build_accounts(rng, n_accounts, atms):
    """Creates customer accounts: home city, tier, limit, typical amount and favourite ATMs."""
    cities = list(config.CITY_COORDS)
    weights = np.array([config.CITY_WEIGHTS[c] for c in cities], dtype=float)
    tiers = list(config.TIER_WEIGHTS)
    accounts = pd.DataFrame({
        "account_id": [f"ACC{i + 1:05d}" for i in range(n_accounts)],
        "account_home_city": rng.choice(cities, size=n_accounts, p=weights / weights.sum()),
        "account_tier": rng.choice(tiers, size=n_accounts, p=[config.TIER_WEIGHTS[t] for t in tiers]),
    })
    accounts["max_txn_limit"] = accounts["account_tier"].map(config.TIER_LIMITS).astype(float)
    typical = accounts["account_tier"].map(config.TIER_TYPICAL).astype(float) * rng.lognormal(0, 0.25, n_accounts)
    accounts["typical_amount"] = _round500(typical)
    by_city = {c: g.index.to_numpy() for c, g in atms.groupby("atm_city")}
    accounts["favourite_atms"] = [
        list(rng.choice(by_city[c], size=min(3, len(by_city[c])), replace=False)) for c in accounts["account_home_city"]]
    return accounts


class _Builder:
    """Collects transaction rows and keeps the ATM / account look-ups in one place."""

    def __init__(self, rng, accounts, atms):
        self.rng, self.accounts, self.atms = rng, accounts.set_index("account_id", drop=False), atms
        self.by_city = {c: g.index.to_numpy() for c, g in atms.groupby("atm_city")}
        self.rows = []

    def row(self, account_id, atm_index, ts, amount, chip, pin_retries, fraud_pattern="none"):
        acc, atm = self.accounts.loc[account_id], self.atms.loc[atm_index]
        amount = float(min(max(amount, 500.0), acc["max_txn_limit"]))
        self.rows.append({
            "account_id": account_id, "timestamp": ts, "amount": amount, "atm_id": atm["atm_id"],
            "atm_city": atm["atm_city"], "atm_location_type": atm["atm_location_type"],
            "atm_lat": atm["atm_lat"], "atm_lon": atm["atm_lon"], "is_other_bank_atm": bool(atm["is_other_bank_atm"]),
            "is_chip_transaction": bool(chip), "pin_retries": int(pin_retries),
            "account_tier": acc["account_tier"], "account_home_city": acc["account_home_city"],
            "max_txn_limit": float(acc["max_txn_limit"]),
            "balance_before": float(round(amount * self.rng.uniform(1.2, 9.0) + self.rng.uniform(0, 5000), 2)),
            config.LABEL: int(fraud_pattern != "none"), config.PATTERN_COLUMN: fraud_pattern,
        })

    def home_atm(self, acc, favourite_share=0.80):
        if self.rng.random() < favourite_share:
            return int(self.rng.choice(acc["favourite_atms"]))
        return int(self.rng.choice(self.by_city[acc["account_home_city"]]))

    def random_atm(self, city=None, min_km=None, from_atm=None):
        """Random ATM, optionally in a given city or at least min_km away from another ATM."""
        pool = self.atms
        if city is not None:
            pool = pool[pool["atm_city"] == city]
        if min_km is not None:
            ref = self.atms.loc[from_atm]
            far = haversine_km(ref["atm_lat"], ref["atm_lon"], pool["atm_lat"], pool["atm_lon"]) >= min_km
            pool = pool[far]
        return int(self.rng.choice(pool.index.to_numpy()))


def _legit_pin(rng):
    return int(rng.choice([0, 1, 2, 3], p=[0.92, 0.06, 0.015, 0.005]))


def _legit_hour(rng):
    return int(rng.integers(0, 6)) if rng.random() < 0.04 else int(np.clip(rng.normal(14, 4.5), 6, 23))


def generate_legitimate(builder, n_target, start, n_days):
    """Normal behaviour + legitimate look-alikes (fast flights, quick maximum withdrawals)."""
    rng, accounts = builder.rng, builder.accounts
    rates = rng.gamma(2.0, 1.0, len(accounts))
    rates = rates * n_target / (rates.sum() * n_days)            # expected withdrawals per day
    days = pd.date_range(start, periods=n_days, freq="D")
    day_weights = np.array([2.0 if d.day in (1, 2, 27, 28, 29, 30, 31) else 1.0 for d in days])
    day_weights = day_weights / day_weights.sum()

    def stamp(day_index, hour=None):
        h = _legit_hour(rng) if hour is None else hour
        return days[day_index] + pd.Timedelta(hours=h, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))

    for (acc_id, acc), rate in zip(accounts.iterrows(), rates):
        for _ in range(int(rng.poisson(rate * n_days))):
            ts = stamp(int(rng.choice(n_days, p=day_weights)))
            atm = builder.home_atm(acc)
            amount = _round500(acc["typical_amount"] * rng.lognormal(0, 0.45))
            at_limit = rng.random() < 0.03
            burst = rng.random() < 0.008
            amount = acc["max_txn_limit"] if (at_limit or burst) else amount
            builder.row(acc_id, atm, ts, amount, rng.random() < 0.92, _legit_pin(rng))
            if burst:                                              # legit: take the limit 2-3 times in a row
                for j in range(int(rng.integers(1, 3))):
                    builder.row(acc_id, atm, ts + pd.Timedelta(minutes=(j + 1) * float(rng.uniform(1, 4))),
                                acc["max_txn_limit"], True, 0)
        if rng.random() < 0.12:                                    # a legitimate trip to a far city
            home_atm = builder.home_atm(acc)
            dest = builder.random_atm(min_km=300, from_atm=home_atm)
            d = int(rng.integers(1, n_days - 4))
            if rng.random() < 0.35:                                # fast trip: airport ATM, then arrival by plane
                dep = stamp(d, hour=int(rng.integers(6, 20)))
                km = float(haversine_km(*builder.atms.loc[home_atm, ["atm_lat", "atm_lon"]],
                                        *builder.atms.loc[dest, ["atm_lat", "atm_lon"]]))
                arrival = dep + pd.Timedelta(hours=km / float(rng.uniform(250, 700)))
                builder.row(acc_id, home_atm, dep, _round500(acc["typical_amount"]), True, 0)
            else:
                arrival = stamp(d)
            for k in range(int(rng.integers(2, 5))):
                builder.row(acc_id, dest, arrival + pd.Timedelta(hours=float(rng.uniform(0, 48)) * (k > 0)),
                            _round500(acc["typical_amount"] * rng.lognormal(0, 0.4)), rng.random() < 0.9, _legit_pin(rng))


def _fraud_episode(builder, pattern, anchor, end):
    """Creates the fraud transactions of one episode attached to a victim's legitimate transaction."""
    rng, acc = builder.rng, builder.accounts.loc[anchor["account_id"]]
    stealth = rng.random() < config.STEALTH_SHARE
    label = pattern + ("_stealth" if stealth else "")
    limit, typical = acc["max_txn_limit"], acc["typical_amount"]
    anchor_atm = builder.atms.index[builder.atms["atm_id"] == anchor["atm_id"]][0]
    t0 = pd.Timestamp(anchor["timestamp"])
    out = []

    def night(base):
        return base.normalize() + pd.Timedelta(hours=int(rng.integers(0, 6)), minutes=int(rng.integers(0, 60)))

    if pattern == "impossible_travel":
        atm = builder.random_atm(min_km=300 if stealth else 400, from_atm=anchor_atm)
        km = float(haversine_km(*builder.atms.loc[anchor_atm, ["atm_lat", "atm_lon"]],
                                *builder.atms.loc[atm, ["atm_lat", "atm_lon"]]))
        gap = km / float(rng.uniform(80, 130)) * 60 if stealth else float(rng.uniform(3, 45))   # minutes
        for j in range(1 if stealth else int(rng.integers(1, 4))):
            amount = typical * rng.uniform(0.8, 1.5) if stealth else limit * rng.uniform(0.6, 1.0)
            out.append((atm, t0 + pd.Timedelta(minutes=gap + j * float(rng.uniform(2, 10))), _round500(amount),
                        rng.random() < (0.9 if stealth else 0.5), int(rng.integers(0, 2))))
    elif pattern == "repeated_max":
        start = t0.normalize() + pd.Timedelta(hours=int(rng.integers(8, 20))) if stealth else night(t0 + pd.Timedelta(days=1))
        atms = [builder.random_atm() for _ in range(int(rng.integers(1, 3)))]
        for j in range(int(rng.integers(3, 6)) if stealth else int(rng.integers(4, 9))):
            amount = limit * rng.uniform(0.7, 0.95) if stealth else limit
            out.append((int(rng.choice(atms)), start + pd.Timedelta(minutes=j * float(rng.uniform(15, 90))),
                        _round500(amount), rng.random() < (0.9 if stealth else 0.3), int(rng.integers(0, 2))))
    elif pattern == "rapid_sequence":
        start = t0.normalize() + pd.Timedelta(days=1, hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))
        atm = builder.random_atm()
        for j in range(int(rng.integers(3, 5)) if stealth else int(rng.integers(4, 8))):
            gap = float(rng.uniform(150, 330)) if stealth else float(rng.uniform(30, 140))
            amount = limit * (rng.uniform(0.3, 0.8) if stealth else rng.uniform(0.5, 1.0))
            out.append((atm, start + pd.Timedelta(seconds=j * gap), _round500(amount),
                        rng.random() < (0.9 if stealth else 0.4), int(rng.integers(0, 3))))
    else:                                                          # skimming_large_amount
        city = acc["account_home_city"] if rng.random() < 0.7 else None
        atm = builder.random_atm(city=city)
        start = (t0.normalize() + pd.Timedelta(days=1, hours=int(rng.integers(10, 18)), minutes=int(rng.integers(0, 60)))
                 if stealth else night(t0 + pd.Timedelta(days=1)))
        for j in range(1 if stealth else int(rng.integers(1, 3))):
            amount = typical * rng.uniform(0.8, 1.3) if stealth else min(limit, typical * rng.uniform(3, 6))
            pin = int(rng.integers(0, 2)) if stealth else int(rng.choice([0, 1, 2, 3], p=[0.3, 0.3, 0.25, 0.15]))
            out.append((atm, start + pd.Timedelta(minutes=j * float(rng.uniform(2, 20))), _round500(amount),
                        rng.random() < (0.92 if stealth else 0.3), pin))
    for atm, ts, amount, chip, pin in out:
        builder.row(acc["account_id"], atm, min(ts, end - pd.Timedelta(minutes=1)), amount, chip, pin, label)
    return len(out)


def generate_dataset(n_accounts=None, n_transactions=None, seed=None, fraud_rate=None):
    """Builds the full seeded dataset and returns (transactions, atm_table, accounts)."""
    n_accounts = n_accounts or config.N_ACCOUNTS
    n_transactions = n_transactions or config.N_TRANSACTIONS
    seed = config.SEED if seed is None else seed
    fraud_rate = config.TARGET_FRAUD_RATE if fraud_rate is None else fraud_rate
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(config.START_DATE)
    end = start + pd.Timedelta(days=config.N_DAYS)

    atms = build_atm_table(rng)
    accounts = build_accounts(rng, n_accounts, atms)
    builder = _Builder(rng, accounts, atms)
    generate_legitimate(builder, int(n_transactions * 0.96), start, config.N_DAYS)
    legit = pd.DataFrame(builder.rows)
    legit = legit.reset_index(drop=True)

    target_fraud = int(round(len(legit) * fraud_rate / (1 - fraud_rate)))
    patterns = ["impossible_travel", "repeated_max", "rapid_sequence", "skimming_large_amount"]
    weights = [0.38, 0.10, 0.11, 0.41]      # episode weights -> about 25% of fraud rows per pattern
    anchors = legit[legit["timestamp"] < end - pd.Timedelta(days=3)].reset_index(drop=True)
    made = 0
    while made < target_fraud:
        anchor = anchors.iloc[int(rng.integers(len(anchors)))]
        made += _fraud_episode(builder, str(rng.choice(patterns, p=weights)), anchor, end)

    data = pd.DataFrame(builder.rows).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    data.insert(0, "transaction_id", [f"TXN{i + 1:06d}" for i in range(len(data))])
    # a little realistic missing data
    for column, share in (("balance_before", 0.005), ("pin_retries", 0.003), ("atm_location_type", 0.003)):
        data.loc[rng.random(len(data)) < share, column] = np.nan
    data["pin_retries"] = data["pin_retries"].astype(float)
    return data[config.RAW_COLUMNS + [config.LABEL, config.PATTERN_COLUMN]], atms, accounts


if __name__ == "__main__":
    frame, _, _ = generate_dataset()
    print(frame.shape, frame[config.LABEL].mean())
'''

SRC["rules.py"] = r'''
"""Business rules written as code. Each rule returns a True/False flag per transaction.

Action levels: 1 = Review (a human checks it), 2 = Block (stop the withdrawal).
All rules read the engineered columns created by features.add_behaviour_features.
"""
import numpy as np
import pandas as pd

import config


def _num(df, column, default=0.0):
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _bool(df, column):
    return df[column].astype(str).str.lower().isin(["true", "1", "1.0"])


def _hour(df):
    return pd.to_datetime(df["timestamp"]).dt.hour


RULES = [
    {"id": "R1", "name": "Impossible travel", "level": 2,
     "condition": "implied speed > 900 km/h and distance from previous ATM > 100 km",
     "reason": "Card used at two ATMs too far apart for the time gap (impossible travel)",
     "fp_risk": "Low - only unusual device clocks or card sharing; flights stay below 900 km/h",
     "func": lambda d: (_num(d, "implied_speed_kmh") > 900) & (_num(d, "distance_from_prev_km") > 100)},
    {"id": "R2", "name": "Very fast travel", "level": 1,
     "condition": "implied speed > 400 km/h and distance from previous ATM > 100 km",
     "reason": "Travel speed between two ATMs is only possible by plane",
     "fp_risk": "Medium - genuine customers who fly right after using an airport ATM",
     "func": lambda d: (_num(d, "implied_speed_kmh") > 400) & (_num(d, "distance_from_prev_km") > 100)},
    {"id": "R3", "name": "Rapid sequence (4+)", "level": 2,
     "condition": "4 or more withdrawals within 10 minutes",
     "reason": "Four or more withdrawals within 10 minutes",
     "fp_risk": "Low - genuine customers rarely need more than 3 withdrawals in 10 minutes",
     "func": lambda d: _num(d, "txn_count_10min") >= 4},
    {"id": "R4", "name": "Rapid sequence (3)", "level": 1,
     "condition": "3 withdrawals within 10 minutes",
     "reason": "Three withdrawals within 10 minutes",
     "fp_risk": "Medium - customers who take the limit two or three times in a row",
     "func": lambda d: _num(d, "txn_count_10min") >= 3},
    {"id": "R5", "name": "Repeated maximum withdrawals (5+)", "level": 2,
     "condition": "5 or more maximum-limit withdrawals within 24 hours",
     "reason": "Five or more maximum-limit withdrawals in 24 hours",
     "fp_risk": "Low - very unusual for a genuine customer",
     "func": lambda d: _num(d, "max_withdrawals_24h") >= 5},
    {"id": "R6", "name": "Repeated maximum withdrawals (3+)", "level": 1,
     "condition": "3 or more maximum-limit withdrawals within 24 hours",
     "reason": "Three or more maximum-limit withdrawals in 24 hours",
     "fp_risk": "Medium - salary day, Eid shopping or travel cash needs",
     "func": lambda d: _num(d, "max_withdrawals_24h") >= 3},
    {"id": "R7", "name": "Amount above 3.5x customer average", "level": 1,
     "condition": "amount > 3.5 x the account's past average, amount >= 10,000 PKR, at least 5 past withdrawals",
     "reason": "Amount is far above (3.5x+) this customer's normal withdrawal",
     "fp_risk": "High - customers who occasionally take their full limit, or one-off needs (rent, wedding, medical bill)",
     "func": lambda d: (_num(d, "amount_vs_avg_ratio", 1.0) > 3.5) & (_num(d, "amount") >= 10000) & (_num(d, "prior_txn_count") >= 5)},
    {"id": "R8", "name": "Night-time large withdrawal at other-bank ATM", "level": 1,
     "condition": "hour between 00:00 and 04:59, amount >= 80% of limit, ATM of another bank",
     "reason": "Large night-time withdrawal at another bank's ATM",
     "fp_risk": "Medium - night-shift workers and late travellers",
     "func": lambda d: (_hour(d) < 5) & (_num(d, "amount_to_limit_ratio") >= 0.8) & _bool(d, "is_other_bank_atm")},
    {"id": "R9", "name": "PIN retries with a large amount", "level": 1,
     "condition": "2 or more PIN retries and amount >= 50% of limit",
     "reason": "Several wrong PIN attempts followed by a large withdrawal",
     "fp_risk": "Medium - customers who simply forgot or mistyped their PIN",
     "func": lambda d: (_num(d, "pin_retries") >= 2) & (_num(d, "amount_to_limit_ratio") >= 0.5)},
    {"id": "R10", "name": "Magstripe use away from home", "level": 1,
     "condition": "card swiped (no chip), ATM outside home city, amount >= 50% of limit",
     "reason": "Magnetic-stripe (skimmable) withdrawal outside the home city",
     "fp_risk": "Medium - damaged chips and older cards while travelling",
     "func": lambda d: (~_bool(d, "is_chip_transaction")) & (~_bool(d, "is_home_city")) & (_num(d, "amount_to_limit_ratio") >= 0.5)},
]


def rules_matrix(df):
    """Returns a DataFrame of True/False flags, one column per rule id."""
    return pd.DataFrame({r["id"]: r["func"](df).to_numpy(dtype=bool) for r in RULES}, index=df.index)


def apply_rules(df):
    """Returns rule_level (0/1/2), rules_fired (text) and rule_reasons (text) for every row."""
    flags = rules_matrix(df)
    levels = np.array([r["level"] for r in RULES])
    level = (flags.to_numpy() * levels).max(axis=1)
    fired = [";".join(c for c, f in zip(flags.columns, row) if f) for row in flags.to_numpy()]
    reason_of = {r["id"]: r["reason"] for r in RULES}
    reasons = ["; ".join(reason_of[c] for c in text.split(";")) if text else "" for text in fired]
    return pd.DataFrame({"rule_level": level.astype(int), "rules_fired": fired, "rule_reasons": reasons}, index=df.index)


def rules_table():
    """The rules table for the report: condition, action, reason and false-positive risk."""
    return pd.DataFrame([{"Rule": r["id"], "Name": r["name"], "Condition": r["condition"],
                          "Action": config.DECISIONS[r["level"]], "Reason": r["reason"],
                          "False-positive risk": r["fp_risk"]} for r in RULES])
'''

SRC["decision.py"] = r'''
"""Decision logic: combines the model's risk score with the business rules.

decision = Block   if a Block rule fired OR risk score >= block threshold
         = Review  if a Review rule fired OR risk score >= review threshold
         = Approve otherwise
The two thresholds are chosen by minimising the total cost on validation data.
"""
import numpy as np
import pandas as pd

import config


def cost_matrix(costs):
    """Rows = decision (Approve, Review, Block); columns = truth (legitimate, fraud)."""
    return np.array([[0.0, costs["missed_fraud"]],
                     [costs["manual_review"], costs["manual_review"]],
                     [costs["false_block"], 0.0]])


def decide(prob, rule_level, t_review, t_block):
    """Returns an integer array: 0 Approve, 1 Review, 2 Block."""
    prob, rule_level = np.asarray(prob, dtype=float), np.asarray(rule_level, dtype=int)
    decision = np.zeros(len(prob), dtype=int)
    decision[(prob >= t_review) | (rule_level >= 1)] = 1
    decision[(prob >= t_block) | (rule_level >= 2)] = 2
    return decision


def total_cost(decision, y_true, costs):
    """Total cost (PKR) of a set of decisions."""
    return float(cost_matrix(costs)[np.asarray(decision), np.asarray(y_true, dtype=int)].sum())


def choose_thresholds(prob, rule_level, y_true, costs, step=0.02):
    """Grid search for the (review, block) thresholds with the lowest total cost.

    Returns t_review, t_block, best_cost and a DataFrame of all tried pairs.
    """
    grid = np.round(np.arange(step, 1.0, step), 4)
    block_options = np.r_[grid, 1.01]                 # 1.01 = the model alone never blocks
    records = []
    for t_r in grid:
        for t_b in block_options[block_options >= t_r]:
            records.append((t_r, t_b, total_cost(decide(prob, rule_level, t_r, t_b), y_true, costs)))
    table = pd.DataFrame(records, columns=["t_review", "t_block", "cost"])
    best = table.loc[table["cost"].idxmin()]
    return float(best["t_review"]), float(best["t_block"]), float(best["cost"]), table


def explain(prob, rule_level, rule_reasons, t_review, t_block):
    """Human-readable reason text for every transaction."""
    out = []
    for p, lvl, why in zip(prob, rule_level, rule_reasons):
        parts = [why] if why else []
        if p >= t_block:
            parts.append(f"Model risk score {p:.2f} is above the block threshold {t_block:.2f}")
        elif p >= t_review:
            parts.append(f"Model risk score {p:.2f} is above the review threshold {t_review:.2f}")
        if not parts:
            parts.append(f"No rule fired and model risk score {p:.2f} is below the review threshold {t_review:.2f}")
        out.append("; ".join(parts))
    return out
'''

SRC["predict.py"] = r'''
"""Scores a CSV of ATM withdrawals and writes the decision and the reason for each one.

Usage:  python src/predict.py --input new_transactions.csv --output decisions.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

import config
import decision as decision_logic
import features
import rules

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "atm_fraud_model.joblib"


def load_bundle(path=None):
    """Loads the saved model bundle (model + thresholds + costs)."""
    return joblib.load(Path(path) if path else DEFAULT_MODEL)


def score_dataframe(raw, bundle):
    """Returns the input rows plus risk_score, decision, rules_fired and reason columns."""
    missing = [c for c in config.REQUIRED_INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    frame = raw.copy()
    if "transaction_id" not in frame.columns:
        frame.insert(0, "transaction_id", [f"NEW{i + 1:06d}" for i in range(len(frame))])
    if not set(config.BEHAVIOUR_COLUMNS).issubset(frame.columns):
        frame = features.add_behaviour_features(frame)         # history is taken from the file itself
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    prob = bundle["model"].predict_proba(frame[config.MODEL_COLUMNS])[:, 1]
    rule_info = rules.apply_rules(frame)
    t_review, t_block = bundle["t_review"], bundle["t_block"]
    level = decision_logic.decide(prob, rule_info["rule_level"], t_review, t_block)
    frame["risk_score"] = prob.round(4)
    frame["decision"] = [config.DECISIONS[i] for i in level]
    frame["rules_fired"] = rule_info["rules_fired"]
    frame["reason"] = decision_logic.explain(prob, rule_info["rule_level"], rule_info["rule_reasons"], t_review, t_block)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score ATM withdrawals for fraud.")
    parser.add_argument("--input", required=True, help="CSV file of new transactions")
    parser.add_argument("--output", required=True, help="where to write the decisions (CSV)")
    parser.add_argument("--model", default=None, help="path to the saved model bundle (default: models/atm_fraud_model.joblib)")
    args = parser.parse_args(argv)
    result = score_dataframe(pd.read_csv(args.input), load_bundle(args.model))
    result.to_csv(args.output, index=False)
    print(result["decision"].value_counts().to_string())
    print(f"Decisions written to {args.output}")


if __name__ == "__main__":
    main()
'''

SRC["test_cases.py"] = r'''
"""Shared test cases: crafted transactions that must trigger exactly the expected rules.

Used by tests/test_project.py (pytest) and by the test table in the report.
"""
import config

BASE_ROW = {
    "transaction_id": "T0001", "account_id": "ACC00001", "timestamp": "2026-02-10 14:30:00",
    "amount": 4000.0, "atm_id": "ATM001", "atm_city": "Multan", "atm_location_type": "Branch",
    "atm_lat": 30.16, "atm_lon": 71.52, "is_other_bank_atm": False, "is_chip_transaction": True,
    "pin_retries": 0.0, "account_tier": "Standard", "account_home_city": "Multan",
    "max_txn_limit": 25000.0, "balance_before": 50000.0,
    "minutes_since_prev": 600.0, "distance_from_prev_km": 0.0, "implied_speed_kmh": 0.0,
    "txn_count_10min": 1.0, "txn_count_1h": 1.0, "max_withdrawals_24h": 0.0,
    "amount_vs_avg_ratio": 1.0, "amount_to_limit_ratio": 0.16, "prior_txn_count": 20.0,
    "is_home_city": True, "is_max_withdrawal": False,
}


def make_row(**overrides):
    """A normal transaction with some fields changed."""
    row = dict(BASE_ROW)
    row.update(overrides)
    return row


# (case id, what we test, field overrides, expected rules fired, expected rule action)
RULE_CASES = [
    ("C00", "Normal daytime withdrawal at home", {}, [], "Approve"),
    ("C01", "R1 impossible travel: 800 km in 32 min", dict(implied_speed_kmh=1500.0, distance_from_prev_km=800.0, minutes_since_prev=32.0), ["R1", "R2"], "Block"),
    ("C02", "R2 very fast travel: 300 km at 600 km/h", dict(implied_speed_kmh=600.0, distance_from_prev_km=300.0, minutes_since_prev=30.0), ["R2"], "Review"),
    ("C03", "R3 rapid sequence: 5 withdrawals in 10 min", dict(txn_count_10min=5.0), ["R3", "R4"], "Block"),
    ("C04", "R4 rapid sequence: 3 withdrawals in 10 min", dict(txn_count_10min=3.0), ["R4"], "Review"),
    ("C05", "R5 repeated max withdrawals: 5 in 24 h", dict(max_withdrawals_24h=5.0), ["R5", "R6"], "Block"),
    ("C06", "R6 repeated max withdrawals: 3 in 24 h", dict(max_withdrawals_24h=3.0), ["R6"], "Review"),
    ("C07", "R7 amount 4.5x the customer average", dict(amount=20000.0, amount_vs_avg_ratio=4.5, amount_to_limit_ratio=0.8, prior_txn_count=10.0), ["R7"], "Review"),
    ("C08", "R8 night large withdrawal, other-bank ATM", dict(timestamp="2026-02-10 02:10:00", is_other_bank_atm=True, amount=22000.0, amount_to_limit_ratio=0.88), ["R8"], "Review"),
    ("C09", "R9 two PIN retries and a large amount", dict(pin_retries=2.0, amount=15000.0, amount_to_limit_ratio=0.6), ["R9"], "Review"),
    ("C10", "R10 magstripe away from home, large amount", dict(is_chip_transaction=False, is_home_city=False, atm_city="Lahore", amount=15000.0, amount_to_limit_ratio=0.6), ["R10"], "Review"),
]
'''

SRC["dashboard.py"] = r'''
"""Streamlit dashboard (Level 2, Option A): single transaction, CSV upload, charts, model results."""
import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
import plotly.express as px           # noqa: E402
import plotly.graph_objects as go     # noqa: E402
import streamlit as st                # noqa: E402

import config                         # noqa: E402
import features                       # noqa: E402
import predict                        # noqa: E402

st.set_page_config(page_title="ATM Fraud Detection", page_icon="🏧", layout="wide")
COLORS = {"Approve": "#2e9e5b", "Review": "#e8a317", "Block": "#d64545"}
NO_PREVIOUS = "No previous withdrawal"


@st.cache_resource
def get_bundle():
    return predict.load_bundle()


@st.cache_data
def get_data():
    for name in ("atm_transactions.csv", "atm_transactions_sample.csv"):
        path = ROOT / "data" / name
        if path.exists():
            frame = pd.read_csv(path, parse_dates=["timestamp"])
            frame["hour"] = frame["timestamp"].dt.hour
            return frame
    return None


bundle = get_bundle()
art = bundle.get("artifacts", {})
data = get_data()
t_review, t_block = bundle["t_review"], bundle["t_block"]

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🏧 ATM Fraud Detection")
st.sidebar.write("DS-505 Data Mining - Scenario 8: ATM withdrawals")
st.sidebar.metric("Scoring model", bundle["model_name"])
st.sidebar.metric("Review threshold", f"{t_review:.2f}")
st.sidebar.metric("Block threshold", f"{t_block:.2f}")
costs = bundle["costs"]
st.sidebar.caption(f"Costs used: missed fraud {costs['missed_fraud']:,.0f} PKR | manual review "
                   f"{costs['manual_review']:,.0f} PKR | false block {costs['false_block']:,.0f} PKR")

st.title("🏧 ATM Withdrawal Fraud Detection")
tab1, tab2, tab3, tab4 = st.tabs(["🔎 Check one withdrawal", "📁 Upload CSV", "📊 Fraud summary charts", "🤖 Model & rules"])

# ------------------------------------------------------------------ TAB 1: single transaction
DEFAULTS = {
    "f_amount": 5000, "f_tier": "Standard", "f_home": "Multan", "f_city": "Multan", "f_loc": "Branch",
    "f_other": False, "f_chip": True, "f_pin": 0, "f_date": datetime.date(2026, 2, 10),
    "f_time": datetime.time(14, 30), "f_balance": 60000, "f_prev": "Multan", "f_gap": 600,
    "f_c10": 1, "f_max24": 0, "f_avg": 6000, "f_hist": 20,
}
PRESETS = {
    "normal": {},
    "impossible": {"f_city": "Lahore", "f_prev": "Multan", "f_gap": 15, "f_amount": 20000, "f_chip": False, "f_other": True},
    "rapid": {"f_gap": 1, "f_c10": 5, "f_amount": 15000, "f_max24": 2, "f_loc": "Roadside"},
    "repeated": {"f_max24": 5, "f_amount": 25000, "f_gap": 40, "f_time": datetime.time(2, 30), "f_other": True},
    "night": {"f_time": datetime.time(2, 15), "f_other": True, "f_amount": 22000, "f_pin": 2, "f_chip": False},
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_preset(name):
    for key, value in {**DEFAULTS, **PRESETS[name]}.items():
        st.session_state[key] = value


def build_single_row(v):
    """Turns the form values into one scored row (history is described by the form)."""
    limit = float(config.TIER_LIMITS[v["f_tier"]])
    amount = float(min(v["f_amount"], limit))
    lat, lon = config.CITY_COORDS[v["f_city"]]
    if v["f_prev"] == NO_PREVIOUS:
        distance, gap = 0.0, float(features.MAX_GAP_MINUTES)
    else:
        plat, plon = config.CITY_COORDS[v["f_prev"]]
        distance, gap = float(features.haversine_km(plat, plon, lat, lon)), float(v["f_gap"])
    is_max = amount >= 0.98 * limit
    return pd.DataFrame([{
        "transaction_id": "FORM-1", "account_id": "FORM-ACCOUNT",
        "timestamp": datetime.datetime.combine(v["f_date"], v["f_time"]), "amount": amount, "atm_id": "FORM-ATM",
        "atm_city": v["f_city"], "atm_location_type": v["f_loc"], "atm_lat": lat, "atm_lon": lon,
        "is_other_bank_atm": v["f_other"], "is_chip_transaction": v["f_chip"], "pin_retries": float(v["f_pin"]),
        "account_tier": v["f_tier"], "account_home_city": v["f_home"], "max_txn_limit": limit,
        "balance_before": float(v["f_balance"]),
        "minutes_since_prev": gap, "distance_from_prev_km": distance,
        "implied_speed_kmh": min(distance / (max(gap, 0.5) / 60.0), features.MAX_SPEED_KMH),
        "txn_count_10min": float(max(v["f_c10"], 1)), "txn_count_1h": float(max(v["f_c10"], 1)),
        "max_withdrawals_24h": float(max(v["f_max24"], 1 if is_max else 0)),
        "amount_vs_avg_ratio": min(amount / v["f_avg"], 20.0) if v["f_hist"] > 0 else 1.0,
        "amount_to_limit_ratio": amount / limit, "prior_txn_count": float(v["f_hist"]),
        "is_home_city": v["f_city"] == v["f_home"], "is_max_withdrawal": is_max,
    }])


with tab1:
    st.subheader("Describe one ATM withdrawal")
    b = st.columns(5)
    b[0].button("✅ Normal withdrawal", on_click=load_preset, args=("normal",))
    b[1].button("✈️ Impossible travel", on_click=load_preset, args=("impossible",))
    b[2].button("⚡ Rapid sequence", on_click=load_preset, args=("rapid",))
    b[3].button("💰 Repeated maximums", on_click=load_preset, args=("repeated",))
    b[4].button("🌙 Night + PIN retries", on_click=load_preset, args=("night",))

    cities = list(config.CITY_COORDS)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**This withdrawal**")
        st.number_input("Amount (PKR)", min_value=500, max_value=50000, step=500, key="f_amount")
        st.selectbox("Account tier", list(config.TIER_LIMITS), key="f_tier")
        st.selectbox("Customer's home city", cities, key="f_home")
        st.number_input("Balance before (PKR)", min_value=0, max_value=5000000, step=1000, key="f_balance")
    with c2:
        st.markdown("**ATM and card**")
        st.selectbox("ATM city", cities, key="f_city")
        st.selectbox("ATM location type", config.LOCATION_TYPES, key="f_loc")
        st.checkbox("ATM belongs to another bank", key="f_other")
        st.checkbox("Chip card read (not magstripe)", key="f_chip")
        st.number_input("PIN retries", min_value=0, max_value=3, step=1, key="f_pin")
        st.date_input("Date", key="f_date")
        st.time_input("Time", key="f_time")
    with c3:
        st.markdown("**Recent history of this card**")
        st.selectbox("City of the previous withdrawal", [NO_PREVIOUS] + cities, key="f_prev")
        st.number_input("Minutes since previous withdrawal", min_value=0, max_value=10080, step=1, key="f_gap")
        st.number_input("Withdrawals in the last 10 min (including this)", min_value=1, max_value=20, step=1, key="f_c10")
        st.number_input("Maximum-limit withdrawals in last 24 h (including this)", min_value=0, max_value=20, step=1, key="f_max24")
        st.number_input("Customer's average past withdrawal (PKR)", min_value=500, max_value=50000, step=500, key="f_avg")
        st.number_input("Number of past withdrawals on record", min_value=0, max_value=1000, step=1, key="f_hist")

    if st.button("Check withdrawal", type="primary"):
        values = {k: st.session_state[k] for k in DEFAULTS}
        if values["f_amount"] > config.TIER_LIMITS[values["f_tier"]]:
            st.warning(f"Amount is above the {values['f_tier']} limit of {config.TIER_LIMITS[values['f_tier']]:,} PKR - the limit is used.")
        row = build_single_row(values)
        result = predict.score_dataframe(row, bundle).iloc[0]
        decision, score = result["decision"], float(result["risk_score"])
        box = {"Approve": st.success, "Review": st.warning, "Block": st.error}[decision]
        box(f"Decision: {decision.upper()}  -  risk score {score * 100:.1f}%")
        left, right = st.columns([1, 2])
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=score * 100, number={"suffix": "%"}, title={"text": "Model risk score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[decision]},
                   "steps": [{"range": [0, t_review * 100], "color": "#e6f4ea"},
                             {"range": [t_review * 100, min(t_block, 1) * 100], "color": "#fdf1d6"},
                             {"range": [min(t_block, 1) * 100, 100], "color": "#fbe3e3"}]}))
        left.plotly_chart(gauge)
        right.markdown("**Reason**")
        right.write(result["reason"])
        right.markdown("**Derived signals**")
        right.write(f"Distance from previous ATM: {result['distance_from_prev_km']:.0f} km  |  implied speed: "
                    f"{result['implied_speed_kmh']:.0f} km/h  |  rules fired: {result['rules_fired'] or 'none'}")

# ------------------------------------------------------------------ TAB 2: upload CSV
with tab2:
    st.subheader("Score a CSV file of withdrawals")
    st.write("Required columns:", ", ".join(config.REQUIRED_INPUT_COLUMNS))
    st.caption("History features (speed, counts in 10 minutes, ...) are calculated from the rows inside the file, per account.")
    sample = ROOT / "data" / "sample_upload.csv"
    if sample.exists():
        st.download_button("Download a sample CSV to try", sample.read_bytes(), file_name="sample_upload.csv", mime="text/csv")
    upload = st.file_uploader("Choose a CSV file", type=["csv"])
    if upload is not None:
        try:
            scored = predict.score_dataframe(pd.read_csv(upload), bundle)
            counts = scored["decision"].value_counts().reindex(config.DECISIONS, fill_value=0)
            k = st.columns(4)
            k[0].metric("Transactions", f"{len(scored):,}")
            for col, name in zip(k[1:], config.DECISIONS[1:] + []):
                col.metric(name, f"{int(counts[name]):,}")
            st.plotly_chart(px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=COLORS,
                                   labels={"x": "Decision", "y": "Transactions"}, title="Decisions"))
            show = ["transaction_id", "account_id", "timestamp", "amount", "atm_city", "risk_score", "decision", "rules_fired", "reason"]
            order = {"Block": 0, "Review": 1, "Approve": 2}
            ranked = scored.assign(_o=scored["decision"].map(order)).sort_values(["_o", "risk_score"], ascending=[True, False])
            st.dataframe(ranked[show].head(300))
            st.download_button("Download all decisions (CSV)", scored.to_csv(index=False).encode("utf-8"),
                               file_name="decisions.csv", mime="text/csv")
        except Exception as error:                                   # show a friendly message instead of a crash
            st.error(f"Could not score this file: {error}")

# ------------------------------------------------------------------ TAB 3: summary charts
with tab3:
    if data is None:
        st.info("No dataset file found in the data folder.")
    else:
        st.subheader("Fraud in the synthetic training data")
        k = st.columns(3)
        k[0].metric("Transactions", f"{len(data):,}")
        k[1].metric("Fraud transactions", f"{int(data[config.LABEL].sum()):,}")
        k[2].metric("Fraud rate", f"{data[config.LABEL].mean() * 100:.2f}%")
        by_hour = data.groupby("hour")[config.LABEL].agg(["mean", "sum"]).reset_index()
        g1, g2 = st.columns(2)
        g1.plotly_chart(px.bar(by_hour, x="hour", y="mean", title="Fraud rate by hour of day",
                               labels={"mean": "Fraud rate", "hour": "Hour"}))
        by_loc = data.groupby("atm_location_type", dropna=False)[config.LABEL].mean().reset_index()
        g2.plotly_chart(px.bar(by_loc, x="atm_location_type", y=config.LABEL, title="Fraud rate by ATM location type",
                               labels={config.LABEL: "Fraud rate", "atm_location_type": "Location type"}))
        by_city = data.groupby("atm_city")[config.LABEL].agg(["mean", "sum"]).reset_index().sort_values("sum", ascending=False)
        g3, g4 = st.columns(2)
        g3.plotly_chart(px.bar(by_city, x="atm_city", y="sum", title="Number of fraud cases by ATM city",
                               labels={"sum": "Fraud cases", "atm_city": "City"}))
        patterns = data[data[config.LABEL] == 1][config.PATTERN_COLUMN].value_counts().reset_index()
        patterns.columns = ["pattern", "count"]
        g4.plotly_chart(px.bar(patterns, x="count", y="pattern", orientation="h", title="Fraud cases by pattern"))
        sampled = data.sample(min(6000, len(data)), random_state=1).assign(
            kind=lambda d: d[config.LABEL].map({0: "Legitimate", 1: "Fraud"}))
        st.plotly_chart(px.box(sampled, x="kind", y="amount", color="kind", title="Withdrawal amount: legitimate vs fraud"))

# ------------------------------------------------------------------ TAB 4: model & rules
with tab4:
    st.subheader("Model comparison on held-out test data")
    if "results" in art:
        st.dataframe(art["results"])
        st.caption("Precision, recall and F1 are for the fraud class. PR-AUC is the area under the precision-recall curve.")
    if "curves" in art:
        fig = go.Figure()
        for name, c in art["curves"].items():
            fig.add_trace(go.Scatter(x=c["recall"], y=c["precision"], mode="lines", name=name))
        fig.update_layout(title="Precision-recall curves (test data)", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig)
    left, right = st.columns(2)
    if "cost_table" in art:
        left.markdown("**Decision cost comparison (test data, PKR)**")
        left.dataframe(art["cost_table"])
    if "cost_curve" in art:
        cc = art["cost_curve"]
        right.plotly_chart(px.line(cc, x="t_review", y="cost", title="Total cost vs review threshold (validation data)"))
    if "importance" in art:
        top = art["importance"].head(15).sort_values("Importance")
        st.plotly_chart(px.bar(top, x="Importance", y="Feature", orientation="h", title="Most important model features"))
    if "rules_table" in art:
        st.markdown("**Business rules**")
        st.dataframe(art["rules_table"])
    if "imbalance" in art:
        st.markdown("**Effect of the imbalance-handling methods**")
        st.dataframe(art["imbalance"])
'''

TEST_FILE = r'''
"""Unit tests for the ATM fraud project. Run with:  python -m pytest tests -q"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config                                   # noqa: E402
import decision                                 # noqa: E402
import features                                 # noqa: E402
import generate_data                            # noqa: E402
import predict                                  # noqa: E402
import rules                                    # noqa: E402
from test_cases import RULE_CASES, make_row     # noqa: E402


@pytest.fixture(scope="module")
def small_data():
    frame, _, _ = generate_data.generate_dataset(n_accounts=150, n_transactions=3000, seed=7)
    return frame


def test_generator_is_reproducible(small_data):
    again, _, _ = generate_data.generate_dataset(n_accounts=150, n_transactions=3000, seed=7)
    pd.testing.assert_frame_equal(small_data, again)


def test_generator_schema_and_fraud_rate(small_data):
    assert list(small_data.columns) == config.RAW_COLUMNS + [config.LABEL, config.PATTERN_COLUMN]
    assert 0.01 <= small_data[config.LABEL].mean() <= 0.03
    assert small_data["transaction_id"].is_unique
    assert (small_data["amount"] <= small_data["max_txn_limit"]).all()
    patterns = set(small_data[config.PATTERN_COLUMN].str.replace("_stealth", "")) - {"none"}
    assert len(patterns) >= 3


def test_haversine_known_distance():
    km = features.haversine_km(*config.CITY_COORDS["Multan"], *config.CITY_COORDS["Lahore"])
    assert 280 < km < 340


def test_behaviour_features_two_withdrawals():
    base = make_row()
    first = dict(base, transaction_id="A", timestamp="2026-02-10 10:00:00", atm_city="Multan", atm_lat=30.1575, atm_lon=71.5249)
    second = dict(base, transaction_id="B", timestamp="2026-02-10 10:30:00", atm_city="Lahore", atm_lat=31.5204, atm_lon=74.3587)
    out = features.add_behaviour_features(pd.DataFrame([second, first]))     # given in the wrong order on purpose
    assert list(out["transaction_id"]) == ["B", "A"]                          # original order is kept
    row = out.iloc[0]
    assert row["minutes_since_prev"] == pytest.approx(30.0)
    assert 280 < row["distance_from_prev_km"] < 340
    assert row["implied_speed_kmh"] > 400
    assert out.iloc[1]["prior_txn_count"] == 0


@pytest.mark.parametrize("case_id,title,overrides,expected_rules,expected_action", RULE_CASES)
def test_each_rule_case(case_id, title, overrides, expected_rules, expected_action):
    result = rules.apply_rules(pd.DataFrame([make_row(**overrides)])).iloc[0]
    fired = [r for r in result["rules_fired"].split(";") if r]
    assert fired == expected_rules, title
    assert ("Approve" if result["rule_level"] == 0 else config.DECISIONS[result["rule_level"]]) == expected_action


def test_there_are_at_least_six_rules():
    assert len(rules.RULES) >= 6
    assert len(rules.rules_table()) == len(rules.RULES)


def test_decision_logic_combines_score_and_rules():
    prob = np.array([0.05, 0.50, 0.95, 0.05, 0.05])
    level = np.array([0, 0, 0, 1, 2])
    result = decision.decide(prob, level, t_review=0.3, t_block=0.9)
    assert list(result) == [0, 1, 2, 1, 2]       # Approve, Review, Block, Review (rule), Block (rule)


def test_cost_thresholds_are_ordered_and_beat_approve_all():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.03).astype(int)
    prob = np.clip(0.15 + 0.6 * y + rng.normal(0, 0.15, 2000), 0, 1)
    t_r, t_b, best, _ = decision.choose_thresholds(prob, np.zeros(2000, dtype=int), y, config.COSTS)
    assert t_r <= t_b
    assert best < decision.total_cost(np.zeros(2000, dtype=int), y, config.COSTS)


def test_preprocessor_has_no_missing_values_and_is_stable(small_data):
    frame = features.add_behaviour_features(small_data)
    pre = features.build_preprocessor().fit(frame[config.MODEL_COLUMNS])
    X = pre.transform(frame[config.MODEL_COLUMNS])
    assert not np.isnan(X).any()
    unseen = frame[config.MODEL_COLUMNS].head(3).copy()
    unseen["atm_city"] = "Atlantis"                                # unseen category must not crash
    assert pre.transform(unseen).shape[1] == X.shape[1]


def test_predict_script_writes_decision_and_reason(small_data, tmp_path):
    frame = features.add_behaviour_features(small_data)
    model = Pipeline([("prep", features.build_preprocessor()),
                      ("clf", LogisticRegression(max_iter=300, class_weight="balanced"))])
    model.fit(frame[config.MODEL_COLUMNS], frame[config.LABEL])
    joblib.dump({"model": model, "t_review": 0.4, "t_block": 0.9, "costs": config.COSTS}, tmp_path / "model.joblib")
    small_data[config.REQUIRED_INPUT_COLUMNS].head(200).to_csv(tmp_path / "in.csv", index=False)
    predict.main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "out.csv"), "--model", str(tmp_path / "model.joblib")])
    out = pd.read_csv(tmp_path / "out.csv")
    assert len(out) == 200
    assert {"risk_score", "decision", "reason", "rules_fired"} <= set(out.columns)
    assert set(out["decision"]) <= set(config.DECISIONS)
    assert out["reason"].str.len().min() > 0


def test_predict_rejects_missing_columns():
    with pytest.raises(ValueError):
        predict.score_dataframe(pd.DataFrame({"amount": [1000]}), {"model": None, "t_review": 0.5, "t_block": 0.9})
'''

config_text = (SRC["config.py"].replace("__SEED__", str(SEED)).replace("__N_ACCOUNTS__", str(N_ACCOUNTS))
               .replace("__N_TRANSACTIONS__", str(N_TRANSACTIONS)).replace("__FRAUD_RATE__", str(FRAUD_RATE))
               .replace("__C_MISS__", str(COST_MISSED_FRAUD)).replace("__C_REVIEW__", str(COST_MANUAL_REVIEW))
               .replace("__C_BLOCK__", str(COST_FALSE_BLOCK)))
SRC["config.py"] = config_text
for name, text in SRC.items():
    with open(os.path.join(DIRS["src"], name), "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")
with open(os.path.join(DIRS["tests"], "test_project.py"), "w", encoding="utf-8") as f:
    f.write(TEST_FILE.strip() + "\n")
print("Source files written:", sorted(SRC) + ["tests/test_project.py"])

# import the project modules (re-run safe: old versions are removed from memory first)
sys.path.insert(0, DIRS["src"])
for module_name in ("config", "features", "generate_data", "rules", "decision", "predict", "test_cases"):
    sys.modules.pop(module_name, None)
import config, features, generate_data, rules, predict, test_cases
import decision as decision_logic


# =====================================================================
# SECTION 4 :  GENERATE THE SYNTHETIC DATASET + DATA DICTIONARY
#   Seeded -> the same data every time. No real customer data is used.
# =====================================================================
banner("SECTION 4: Synthetic ATM-withdrawal data")
data, atm_table, account_table = generate_data.generate_dataset()
data.to_csv(os.path.join(DIRS["data"], "atm_transactions.csv"), index=False)
print(f"Rows: {len(data):,} | accounts: {data['account_id'].nunique():,} | ATMs: {len(atm_table)} | "
      f"fraud rows: {int(data[config.LABEL].sum()):,} ({data[config.LABEL].mean() * 100:.2f}%)")

# History features (only past data per account) used by the model and the rules
F = features.add_behaviour_features(data)

DICTIONARY = [
    ("transaction_id", "ID text", "Unique id of the withdrawal", "identifier (not used by the model)"),
    ("account_id", "ID text", "Customer account that owns the card; used to build the history features", "identifier (history key)"),
    ("timestamp", "timestamp", "Date and time of the withdrawal", "feature (hour, weekday, night flags)"),
    ("amount", "numeric", "Withdrawn amount in PKR (multiples of 500)", "feature"),
    ("atm_id", "ID text", "Identifier of the ATM", "identifier (not used by the model)"),
    ("atm_city", "categorical", "City where the ATM is located", "feature"),
    ("atm_location_type", "categorical", "Branch, Mall, Market, Petrol Pump or Roadside (can be missing)", "feature"),
    ("atm_lat", "numeric", "ATM latitude", "feature (also used for distance)"),
    ("atm_lon", "numeric", "ATM longitude", "feature (also used for distance)"),
    ("is_other_bank_atm", "boolean", "True if the ATM belongs to another bank's network", "feature"),
    ("is_chip_transaction", "boolean", "True if the chip was read, False if the magnetic stripe was swiped", "feature"),
    ("pin_retries", "numeric (count)", "Wrong PIN attempts before this withdrawal, 0-3 (can be missing)", "feature"),
    ("account_tier", "categorical", "Basic, Standard or Premium account", "feature"),
    ("account_home_city", "categorical", "Home city of the customer", "feature"),
    ("max_txn_limit", "numeric", "Maximum PKR allowed per withdrawal for this tier", "feature"),
    ("balance_before", "numeric", "Account balance before the withdrawal, PKR (simplified, can be missing)", "feature"),
    ("is_fraud", "boolean (0/1)", "1 = fraudulent withdrawal, 0 = genuine", "LABEL"),
    ("fraud_pattern", "categorical", "Which fraud pattern created the row (suffix _stealth = made to look normal); 'none' for genuine", "label metadata (never a feature)"),
    ("minutes_since_prev", "numeric", "Minutes since the account's previous withdrawal (7 days if none)", "feature (derived)"),
    ("distance_from_prev_km", "numeric", "Kilometres between this ATM and the previous ATM used", "feature (derived)"),
    ("implied_speed_kmh", "numeric", "distance / time since previous withdrawal, capped at 2000 (impossible-travel signal)", "feature (derived)"),
    ("txn_count_10min", "numeric (count)", "Withdrawals by this account in the last 10 minutes including this one", "feature (derived)"),
    ("txn_count_1h", "numeric (count)", "Withdrawals by this account in the last hour including this one", "feature (derived)"),
    ("max_withdrawals_24h", "numeric (count)", "Withdrawals at (almost) the full limit in the last 24 hours including this one", "feature (derived)"),
    ("amount_vs_avg_ratio", "numeric", "Amount divided by the account's average past amount (capped at 20; 1 if no history)", "feature (derived)"),
    ("amount_to_limit_ratio", "numeric", "Amount divided by the account's per-withdrawal limit", "feature (derived)"),
    ("prior_txn_count", "numeric (count)", "Number of earlier withdrawals of this account", "feature (derived)"),
    ("is_home_city", "boolean", "True if the ATM city equals the customer's home city", "feature (derived)"),
    ("is_max_withdrawal", "boolean", "True if the amount is at least 98% of the limit", "feature (derived)"),
]
first = F.iloc[0]
data_dictionary = pd.DataFrame(
    [{"Column": c, "Type": t, "Description": d, "Example": str(first[c]) if c in F.columns else "", "Role": r}
     for c, t, d, r in DICTIONARY])
data_dictionary.to_csv(os.path.join(DIRS["reports"], "data_dictionary.csv"), index=False)
show(data_dictionary, 40)

FRAUD_PATTERNS = pd.DataFrame({
    "Pattern": ["impossible_travel (compulsory)", "repeated_max (compulsory)", "rapid_sequence (compulsory)",
                "skimming_large_amount (common)"],
    "How it is generated": [
        "A fraudster uses a cloned card at an ATM 400+ km away within 3-45 minutes of the genuine use (1-3 withdrawals)",
        "4-8 withdrawals of exactly the maximum limit within a few hours, mostly at night, at 1-2 ATMs",
        "4-7 withdrawals within 10 minutes (30-140 s apart) at one ATM",
        "1-2 withdrawals of 3-6x the customer's normal amount at an unfamiliar ATM, often at night, magstripe, PIN retries"],
    "Looks-normal (stealth) version, 35% of episodes": [
        "Same-looking trip speed (80-130 km/h) and a normal amount",
        "Amount 70-95% of the limit, daytime, chip card, only 3-5 withdrawals",
        "Only 3-4 withdrawals spaced 2.5-5.5 minutes apart, smaller amounts",
        "Normal amount, daytime, chip card, home-city ATM"]})
LEGIT_LOOKALIKES = ("Legitimate cases that look suspicious: customers who fly (fast travel after an airport ATM), take the "
                    "limit 2-3 times in a row, withdraw the maximum on pay-day, or retry their PIN.")
print("\n" + LEGIT_LOOKALIKES)


# =====================================================================
# SECTION 5 :  EXPLORATORY DATA ANALYSIS (EDA)  - checks with assertions + 6 plots
# =====================================================================
banner("SECTION 5: EDA")
FIGURES = []          # (file path, caption) - reused in the PDF report

def save_figure(fig, name, caption):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.show()
    plt.close(fig)
    FIGURES.append((path, caption))
    print(caption)

def check(condition, message):
    """An assertion that also prints what was verified."""
    assert condition, "CHECK FAILED: " + message
    print("  [OK]", message)

print("Class balance:")
balance = data[config.LABEL].value_counts().rename({0: "Genuine", 1: "Fraud"}).to_frame("Transactions")
balance["Share %"] = (balance["Transactions"] / len(data) * 100).round(2)
show(balance)
print("\nMissing values:")
missing = data.isna().sum().to_frame("Missing")
missing["Share %"] = (missing["Missing"] / len(data) * 100).round(3)
show(missing[missing["Missing"] > 0])
print("\nOutlier check (IQR rule):")
outlier_rows = []
for column in ["amount", "balance_before", "implied_speed_kmh", "txn_count_10min", "minutes_since_prev"]:
    s = F[column].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    n_out = int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())
    outlier_rows.append({"Column": column, "Outliers (IQR rule)": n_out, "Share %": round(n_out / len(s) * 100, 2)})
show(pd.DataFrame(outlier_rows))

print("\nAssertions:")
check(len(data) >= 20000, f"at least 20,000 transactions ({len(data):,})")
check(data["account_id"].nunique() >= 100, f"at least 100 accounts ({data['account_id'].nunique():,})")
check(1 <= data[config.LABEL].mean() * 100 <= 3, f"fraud rate between 1% and 3% ({data[config.LABEL].mean() * 100:.2f}%)")
feature_columns = [c for c in data.columns if c not in ("transaction_id", config.LABEL, config.PATTERN_COLUMN)]
check(len(feature_columns) >= 10, f"at least 10 raw features ({len(feature_columns)})")
kinds = {"numeric": data[feature_columns].select_dtypes("number").shape[1] > 0,
         "categorical": any(data[c].dtype == object or pd.api.types.is_string_dtype(data[c]) for c in config.CATEGORICAL_FEATURES),
         "timestamp": pd.api.types.is_datetime64_any_dtype(data["timestamp"]),
         "boolean": pd.api.types.is_bool_dtype(data["is_chip_transaction"])}
check(all(kinds.values()), f"at least 4 feature types present: {list(kinds)}")
check(data["transaction_id"].is_unique, "transaction ids are unique")
check((data["amount"] > 0).all(), "all amounts are positive")
check((data["amount"] <= data["max_txn_limit"]).all(), "no amount is above the account limit")
check(data[["atm_lat", "atm_lon"]].notna().all().all() and data["atm_lat"].between(23, 36).all()
      and data["atm_lon"].between(60, 78).all(), "ATM coordinates lie inside Pakistan's bounding box")
check(data.isna().mean().max() < 0.02, "no column has more than 2% missing values")
n_patterns = data.loc[data[config.LABEL] == 1, config.PATTERN_COLUMN].str.replace("_stealth", "", regex=False).nunique()
check(n_patterns >= 3, f"at least 3 distinct fraud patterns ({n_patterns})")
check((F["implied_speed_kmh"] <= features.MAX_SPEED_KMH).all(), "implied speed is capped at 2000 km/h")

# ---- plots
hours = F["timestamp"].dt.hour
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(["Genuine", "Fraud"], data[config.LABEL].value_counts().sort_index().values, color=["#2e9e5b", "#d64545"])
ax[0].set_title("Class balance"); ax[0].set_ylabel("Transactions")
pat = data.loc[data[config.LABEL] == 1, config.PATTERN_COLUMN].value_counts().sort_values()
base_counts = data.loc[data[config.LABEL] == 1, config.PATTERN_COLUMN].str.replace("_stealth", "", regex=False).value_counts()
ax[1].barh(pat.index, pat.values, color="#d64545"); ax[1].set_title("Fraud rows by pattern")
save_figure(fig, "fig1_class_balance.png", f"Figure 1: Fraud is rare ({data[config.LABEL].mean() * 100:.1f}% of withdrawals). The four fraud patterns contribute between {base_counts.min()} and {base_counts.max()} fraud rows each; part of every pattern is a 'stealth' version that looks normal.")

rate_by_hour = F.groupby(hours)[config.LABEL].mean() * 100
top_hours = ", ".join(f"{h:02d}:00" for h in rate_by_hour.sort_values(ascending=False).head(3).index)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(rate_by_hour.index, rate_by_hour.values, color="#4c72b0"); ax.set_xlabel("Hour of day"); ax.set_ylabel("Fraud rate (%)")
ax.set_title("Fraud rate by hour of day")
save_figure(fig, "fig2_fraud_by_hour.png", f"Figure 2: The fraud rate is highest at hours {top_hours} (night-time attacks) and low during the day, when most genuine withdrawals happen.")

fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.linspace(0, F["amount"].max(), 31)
ax.hist(F.loc[F[config.LABEL] == 0, "amount"], bins=bins, alpha=0.6, density=True, label="Genuine", color="#2e9e5b")
ax.hist(F.loc[F[config.LABEL] == 1, "amount"], bins=bins, alpha=0.6, density=True, label="Fraud", color="#d64545")
ax.set_xlabel("Amount (PKR)"); ax.set_ylabel("Density"); ax.legend(); ax.set_title("Withdrawal amount")
save_figure(fig, "fig3_amount_distribution.png", "Figure 3: Fraudulent withdrawals concentrate near the account limit, but many genuine withdrawals overlap, so amount alone is not enough.")

fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.linspace(0, np.log10(features.MAX_SPEED_KMH + 1), 30)
ax.hist(np.log10(F.loc[F[config.LABEL] == 0, "implied_speed_kmh"] + 1), bins=bins, alpha=0.6, density=True, label="Genuine", color="#2e9e5b")
ax.hist(np.log10(F.loc[F[config.LABEL] == 1, "implied_speed_kmh"] + 1), bins=bins, alpha=0.6, density=True, label="Fraud", color="#d64545")
ax.set_xlabel("log10(implied speed km/h + 1)"); ax.set_ylabel("Density"); ax.legend(); ax.set_title("Implied travel speed between ATMs")
save_figure(fig, "fig4_implied_speed.png", "Figure 4: Impossible-travel fraud creates a tail of very high implied speeds; a few genuine flights also reach high speeds (legitimate look-alikes).")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
by_loc = (F.groupby(F["atm_location_type"].fillna("Unknown"))[config.LABEL].mean() * 100).sort_values()
ax[0].barh(by_loc.index, by_loc.values, color="#4c72b0"); ax[0].set_title("Fraud rate (%) by ATM location type")
by_bank = F.groupby(F["is_other_bank_atm"].map({True: "Other bank ATM", False: "Own bank ATM"}))[config.LABEL].mean() * 100
ax[1].bar(by_bank.index, by_bank.values, color="#dd8452"); ax[1].set_title("Fraud rate (%) by ATM network")
save_figure(fig, "fig5_fraud_by_category.png", f"Figure 5: Fraud rate by ATM location type (highest: {by_loc.idxmax()}, {by_loc.max():.1f}%; lowest: {by_loc.idxmin()}, {by_loc.min():.1f}%) and by network (own bank {by_bank.get('Own bank ATM', float('nan')):.1f}%, other bank {by_bank.get('Other bank ATM', float('nan')):.1f}%).")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
r10 = F.assign(c=F["txn_count_10min"].clip(upper=6)).groupby("c")[config.LABEL].mean() * 100
ax[0].bar(r10.index.astype(int), r10.values, color="#8172b3"); ax[0].set_xlabel("Withdrawals in last 10 min (6 = 6+)"); ax[0].set_ylabel("Fraud rate (%)")
r24 = F.assign(c=F["max_withdrawals_24h"].clip(upper=6)).groupby("c")[config.LABEL].mean() * 100
ax[1].bar(r24.index.astype(int), r24.values, color="#937860"); ax[1].set_xlabel("Max-limit withdrawals in last 24 h (6 = 6+)")
save_figure(fig, "fig6_velocity_features.png", "Figure 6: The fraud rate rises sharply with the number of withdrawals in 10 minutes and with repeated maximum withdrawals.")


# =====================================================================
# SECTION 6 :  SPLIT + MODELS + EVALUATION   (preprocessing lives INSIDE the scikit-learn Pipeline)
#   60% train | 20% validation (choose thresholds) | 20% test (final scores, held out)
#   Stratified, so every part keeps the same fraud rate.
# =====================================================================
banner("SECTION 6: Models and evaluation")

def best_f1_threshold(y_true, score):
    """Score threshold with the best F1 for the fraud class (chosen on validation data only)."""
    p, r, t = precision_recall_curve(y_true, score)
    if len(t) == 0:
        return 0.5
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(t[int(np.argmax(f1))])

def evaluate(y_true, score, threshold):
    """Fraud-class precision, recall, F1, PR-AUC and the confusion matrix on the given data."""
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"Threshold": round(float(threshold), 4), "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_true, pred, zero_division=0), 4), "F1": round(f1_score(y_true, pred, zero_division=0), 4),
            "PR-AUC": round(float(average_precision_score(y_true, score)), 4), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

def thin(values, n=250):
    idx = np.unique(np.linspace(0, len(values) - 1, min(len(values), n)).astype(int))
    return np.asarray(values)[idx]

def run_experiment(X_tr, y_tr, X_va, y_va, X_te, y_te, make_prep, rule_col, rf_trees=150):
    """Trains and evaluates: 2 baselines, Logistic Regression, Decision Tree, Random Forest, Isolation Forest."""
    rows, models, val_ap, curves, test_scores, thresholds = [], {}, {}, {}, {}, {}

    def record(name, s_va, s_te, thr=None):
        thr = best_f1_threshold(y_va, s_va) if thr is None else thr
        rows.append({"Model": name, **evaluate(y_te, s_te, thr)})
        val_ap[name] = float(average_precision_score(y_va, s_va))
        p, r, _ = precision_recall_curve(y_te, s_te)
        curves[name] = {"precision": thin(p), "recall": thin(r)}
        test_scores[name], thresholds[name] = np.asarray(s_te), thr

    zeros_va, zeros_te = np.zeros(len(y_va)), np.zeros(len(y_te))
    record("Baseline 1: majority class (always genuine)", zeros_va, zeros_te, thr=0.5)
    record(f"Baseline 2: single rule on {rule_col}", X_va[rule_col].to_numpy(float), X_te[rule_col].to_numpy(float))
    supervised = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=rf_trees, min_samples_leaf=3, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
    }
    for name, clf in supervised.items():
        print(f"  training {name} ...")
        model = Pipeline([("prep", make_prep()), ("clf", clf)]).fit(X_tr, y_tr)
        models[name] = model
        record(name, model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1])
    print("  training Isolation Forest (anomaly detector, no labels used) ...")
    prep = make_prep().fit(X_tr)
    iso = IsolationForest(n_estimators=200, contamination=float(y_tr.mean()), random_state=SEED, n_jobs=-1).fit(prep.transform(X_tr))
    models["Isolation Forest"] = (prep, iso)
    record("Isolation Forest (anomaly detector)", -iso.score_samples(prep.transform(X_va)), -iso.score_samples(prep.transform(X_te)))
    table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    return {"table": table, "models": models, "val_ap": val_ap, "curves": curves, "test_scores": test_scores, "thresholds": thresholds}

X = F[config.MODEL_COLUMNS]
y = F[config.LABEL]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"Train {len(X_tr):,} (fraud {int(y_tr.sum())}) | Validation {len(X_va):,} (fraud {int(y_va.sum())}) | Test {len(X_te):,} (fraud {int(y_te.sum())})")
check(abs(y_tr.mean() - y_te.mean()) < 0.003, "stratified split keeps the fraud rate equal in train and test")

exp = run_experiment(X_tr, y_tr, X_va, y_va, X_te, y_te, features.build_preprocessor, "implied_speed_kmh")
results_table = exp["table"]
print("\nRESULTS ON HELD-OUT TEST DATA (fraud class; thresholds chosen on validation data):")
show(results_table)
results_table.to_csv(os.path.join(DIRS["reports"], "results_table.csv"), index=False)

supervised_names = ["Logistic Regression", "Decision Tree", "Random Forest"]
best_name = max(supervised_names, key=lambda n: exp["val_ap"][n])
best_model = exp["models"][best_name]
print(f"\nBest supervised model (highest validation PR-AUC): {best_name}")

fig, ax = plt.subplots(figsize=(7, 4.4))
for name, c in exp["curves"].items():
    ax.plot(c["recall"], c["precision"], label=name.split(":")[0] if name.startswith("Baseline") else name)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curves (test data)"); ax.legend(fontsize=7)
save_figure(fig, "fig7_pr_curves.png", "Figure 7: Precision-recall curves on held-out test data. The supervised models and the Isolation Forest are far above the baselines.")


# =====================================================================
# SECTION 7 :  IMBALANCE HANDLING - what does each method change?   (Random Forest, test data)
# =====================================================================
banner("SECTION 7: Imbalance-handling methods")

def fit_forest(Xa, ya, class_weight):
    return Pipeline([("prep", features.build_preprocessor()),
                     ("clf", RandomForestClassifier(n_estimators=100, min_samples_leaf=3, class_weight=class_weight,
                                                    n_jobs=-1, random_state=SEED))]).fit(Xa, ya)

rows = []
plain = fit_forest(X_tr, y_tr, None)
weighted = fit_forest(X_tr, y_tr, "balanced_subsample")
fraud_idx, legit_idx = y_tr[y_tr == 1].index, y_tr[y_tr == 0].index
over_idx = np.r_[legit_idx, resample(fraud_idx, replace=True, n_samples=int(0.3 * len(legit_idx)), random_state=SEED)]
under_idx = np.r_[fraud_idx, resample(legit_idx, replace=False, n_samples=10 * len(fraud_idx), random_state=SEED)]
oversampled = fit_forest(X_tr.loc[over_idx], y_tr.loc[over_idx], None)
undersampled = fit_forest(X_tr.loc[under_idx], y_tr.loc[under_idx], None)
for label, model, tune in [
        ("No handling (threshold 0.5)", plain, False), ("Threshold tuning only", plain, True),
        ("Class weights (threshold 0.5)", weighted, False), ("Class weights + threshold tuning", weighted, True),
        ("Random oversampling of fraud (threshold 0.5)", oversampled, False),
        ("Random undersampling of genuine (threshold 0.5)", undersampled, False)]:
    thr = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1]) if tune else 0.5
    rows.append({"Strategy": label, **evaluate(y_te, model.predict_proba(X_te)[:, 1], thr)})
imbalance_table = pd.DataFrame(rows)
show(imbalance_table)
imbalance_table.to_csv(os.path.join(DIRS["reports"], "imbalance_effect.csv"), index=False)
base = imbalance_table.iloc[0]
changes = []
for _, r in imbalance_table.iloc[1:].iterrows():
    changes.append(f"{r['Strategy']}: recall {r['Recall'] * 100:.1f}% ({(r['Recall'] - base['Recall']) * 100:+.1f} pp), "
                   f"precision {r['Precision'] * 100:.1f}% ({(r['Precision'] - base['Precision']) * 100:+.1f} pp), F1 {r['F1']:.3f}")
top = imbalance_table.loc[imbalance_table["F1"].idxmax(), "Strategy"]
IMBALANCE_TEXT = (f"Without any handling the forest reaches recall {base['Recall'] * 100:.1f}%, precision {base['Precision'] * 100:.1f}% and F1 {base['F1']:.3f}. "
                  "Effect of each method relative to this: " + " | ".join(changes) + f". Highest F1: {top}. "
                  "The final system uses class weights in all supervised models and then chooses the alert thresholds by cost (Section 8), "
                  "because a missed fraud is far more expensive than a review.")
print("\nEFFECT:", IMBALANCE_TEXT)


# =====================================================================
# SECTION 8 :  BUSINESS RULES + COST-BASED DECISION LOGIC  (Approve / Review / Block)
# =====================================================================
banner("SECTION 8: Rules, costs and decisions")
rule_info = rules.apply_rules(F)
flags = rules.rules_matrix(F)
rules_df = rules.rules_table()
rules_df["Times fired"] = [int(flags[r].sum()) for r in rules_df["Rule"]]
rules_df["Fraud among fired (precision %)"] = [round(float(F.loc[flags[r], config.LABEL].mean() * 100), 1) if flags[r].any() else 0.0
                                               for r in rules_df["Rule"]]
rules_df.to_csv(os.path.join(DIRS["reports"], "rules_table.csv"), index=False)
show(rules_df[["Rule", "Name", "Condition", "Action", "Reason", "False-positive risk", "Times fired", "Fraud among fired (precision %)"]])

levels_va, levels_te = rule_info.loc[X_va.index, "rule_level"].to_numpy(), rule_info.loc[X_te.index, "rule_level"].to_numpy()
p_va, p_te = best_model.predict_proba(X_va)[:, 1], best_model.predict_proba(X_te)[:, 1]
costs = config.COSTS
cost_assumptions = pd.DataFrame([
    {"Cost item": "Missed fraud (fraud is approved)", "PKR": costs["missed_fraud"], "Why": "Money lost to the fraudster plus the bank's refund handling"},
    {"Cost item": "Manual review (analyst checks a transaction)", "PKR": costs["manual_review"], "Why": "A few minutes of analyst time per alert"},
    {"Cost item": "False block (genuine customer blocked)", "PKR": costs["false_block"], "Why": "Complaint handling, lost trust and a customer left without cash"},
    {"Cost item": "Blocked fraud / approved genuine", "PKR": 0, "Why": "The desired outcomes have no extra cost"}])
show(cost_assumptions)

t_review, t_block, best_val_cost, grid = decision_logic.choose_thresholds(p_va, levels_va, y_va.to_numpy(), costs)
cost_curve = grid[grid["t_block"] == t_block][["t_review", "cost"]].reset_index(drop=True)
t_review_m, t_block_m, _, _ = decision_logic.choose_thresholds(p_va, np.zeros(len(p_va), dtype=int), y_va.to_numpy(), costs)
block_text = "never blocks on score alone (blocks come from rules)" if t_block > 1 else f"{t_block:.2f}"
THRESHOLD_TEXT = (f"Thresholds were chosen by minimising the total cost on validation data: review at risk score >= {t_review:.2f}, "
                  f"block at risk score >= {block_text}. Because a missed fraud costs {costs['missed_fraud'] / costs['manual_review']:.0f} "
                  f"times a manual review, the best review threshold is low; blocking is reserved for very high scores and the hard rules.")
print("\n" + THRESHOLD_TEXT)

def strategy_row(name, dec, y_true):
    dec, y_true = np.asarray(dec), np.asarray(y_true)
    total = decision_logic.total_cost(dec, y_true, costs)
    return {"Strategy": name, "Approve": int((dec == 0).sum()), "Review": int((dec == 1).sum()), "Block": int((dec == 2).sum()),
            "Fraud caught": int(((dec > 0) & (y_true == 1)).sum()), "Fraud missed": int(((dec == 0) & (y_true == 1)).sum()),
            "Genuine blocked": int(((dec == 2) & (y_true == 0)).sum()), "Genuine reviewed": int(((dec == 1) & (y_true == 0)).sum()),
            "Total cost (PKR)": round(total)}

y_te_arr = y_te.to_numpy()
final_dec = decision_logic.decide(p_te, levels_te, t_review, t_block)
cost_table = pd.DataFrame([
    strategy_row("1. Approve everything (no system)", np.zeros(len(y_te_arr), dtype=int), y_te_arr),
    strategy_row("2. Rules only", decision_logic.decide(np.zeros(len(y_te_arr)), levels_te, 1.01, 1.01), y_te_arr),
    strategy_row(f"3. Model only ({best_name})", decision_logic.decide(p_te, np.zeros(len(y_te_arr), dtype=int), t_review_m, t_block_m), y_te_arr),
    strategy_row("4. FINAL: model + rules", final_dec, y_te_arr)])
cost_table["Saved vs approve-all (PKR)"] = cost_table.loc[0, "Total cost (PKR)"] - cost_table["Total cost (PKR)"]
print("\nDECISION OUTCOMES ON HELD-OUT TEST DATA:")
show(cost_table)
cost_table.to_csv(os.path.join(DIRS["reports"], "cost_table.csv"), index=False)

extra = float(cost_table.iloc[3]["Total cost (PKR)"] - cost_table.iloc[2]["Total cost (PKR)"])
if extra > 0:
    RULES_EFFECT_TEXT = (f"Observation: on this test set the rules add {extra:,.0f} PKR of extra review cost compared with the model alone, because the model already detects most "
                         "of the same cases. The rules are still kept: they give a clear written reason for every alert, they protect against a model failure or a brand-new fraud pattern, "
                         "and the hard-block rules need no training data. If cost were the only goal, high false-positive rules such as R7 could be removed.")
else:
    RULES_EFFECT_TEXT = (f"Observation: adding the rules lowers the total cost by {-extra:,.0f} PKR compared with the model alone, and every alert also gets a clear written reason.")
print("\n" + RULES_EFFECT_TEXT)

decision_matrix = pd.crosstab(pd.Series([config.DECISIONS[i] for i in final_dec], name="Decision"),
                              pd.Series(np.where(y_te_arr == 1, "Fraud", "Genuine"), name="Truth")).reindex(config.DECISIONS).fillna(0).astype(int)
print("\nFinal decisions vs truth (test data):")
show(decision_matrix)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
im = ax[0].imshow(decision_matrix.reindex(columns=["Genuine", "Fraud"]).to_numpy(), cmap="Blues")
ax[0].set_xticks([0, 1], ["Genuine", "Fraud"]); ax[0].set_yticks([0, 1, 2], config.DECISIONS); ax[0].set_title("Final decisions vs truth (test)")
for (i, j), v in np.ndenumerate(decision_matrix.reindex(columns=["Genuine", "Fraud"]).to_numpy()):
    ax[0].text(j, i, f"{v:,}", ha="center", va="center", color="black")
ax[0].grid(False)
ax[1].plot(cost_curve["t_review"], cost_curve["cost"], marker="o", ms=3)
ax[1].axvline(t_review, color="red", ls="--", label=f"chosen {t_review:.2f}")
ax[1].set_xlabel("Review threshold"); ax[1].set_ylabel("Total cost on validation data (PKR)"); ax[1].set_title("Cost vs review threshold"); ax[1].legend()
save_figure(fig, "fig8_decisions_and_cost.png", "Figure 8: Left - final Approve/Review/Block decisions against the truth on test data (the confusion matrix of the full system). Right - total cost versus the review threshold; the red line is the chosen threshold.")

# group-wise error check (ethics): how do customer groups experience the system?
test_groups = F.loc[X_te.index].assign(decision=final_dec, truth=y_te_arr)
fair_rows = []
for tier, g in test_groups.groupby("account_tier"):
    gen, fra = g[g["truth"] == 0], g[g["truth"] == 1]
    fair_rows.append({"Account tier": tier, "Transactions": len(g),
                      "Genuine reviewed or blocked %": round(float((gen["decision"] > 0).mean() * 100), 2),
                      "Genuine blocked %": round(float((gen["decision"] == 2).mean() * 100), 2),
                      "Fraud caught %": round(float((fra["decision"] > 0).mean() * 100), 1) if len(fra) else np.nan})
fairness_table = pd.DataFrame(fair_rows)
print("\nGroup check by account tier (test data):")
show(fairness_table)

# feature importance of the scoring model
clf = best_model.named_steps["clf"]
names = best_model.named_steps["prep"].get_feature_names_out()
values = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
importance_df = pd.DataFrame({"Feature": names, "Importance": values}).sort_values("Importance", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 4.2))
top = importance_df.head(12).iloc[::-1]
ax.barh(top["Feature"], top["Importance"], color="#4c72b0"); ax.set_title(f"Top features - {best_name}")
save_figure(fig, "fig9_feature_importance.png", f"Figure 9: The most important inputs of the {best_name} scoring model are {', '.join(importance_df['Feature'].head(3))}.")


# =====================================================================
# SECTION 9 :  SAVE THE MODEL + EVERYTHING THE DASHBOARD SHOWS
# =====================================================================
banner("SECTION 9: Save model")
bundle = {
    "model": best_model, "model_name": best_name, "t_review": float(t_review), "t_block": float(t_block), "costs": dict(costs),
    "artifacts": {"results": results_table, "imbalance": imbalance_table, "rules_table": rules_df, "cost_table": cost_table,
                  "cost_curve": cost_curve, "importance": importance_df, "curves": exp["curves"],
                  "data_dictionary": data_dictionary},
}
model_path = os.path.join(DIRS["models"], "atm_fraud_model.joblib")
joblib.dump(bundle, model_path, compress=3)
print(f"Model saved: {model_path} ({os.path.getsize(model_path) / 1e6:.1f} MB)")

# files for the upload demo + a small data sample (the zip only contains the sample, not the full data)
frauds_accounts = data.loc[data[config.LABEL] == 1, "account_id"].drop_duplicates().sample(15, random_state=SEED)
other_accounts = data.loc[~data["account_id"].isin(frauds_accounts), "account_id"].drop_duplicates().sample(15, random_state=SEED)
upload_cols = ["transaction_id"] + config.REQUIRED_INPUT_COLUMNS[:3] + ["atm_id"] + config.REQUIRED_INPUT_COLUMNS[3:]
upload_cols = [c for c in config.RAW_COLUMNS if c in upload_cols]
sample_upload = data[data["account_id"].isin(list(frauds_accounts) + list(other_accounts))][upload_cols]
sample_upload.to_csv(os.path.join(DIRS["data"], "sample_upload.csv"), index=False)
data.sample(2000, random_state=SEED).sort_values("timestamp").to_csv(os.path.join(DIRS["data"], "atm_transactions_sample.csv"), index=False)
print(f"Sample files written (upload demo: {len(sample_upload):,} rows).")


# =====================================================================
# SECTION 10 :  PUBLIC BENCHMARK DATASET  (same pipeline, second experiment)
#   Default: Kaggle "Credit Card Fraud Detection" (ULB Machine Learning Group, 2013 European card data).
#   Needs instructor approval; licence is shown on the Kaggle dataset page (cite it in the report).
# =====================================================================
banner("SECTION 10: Benchmark experiment on a public dataset")
benchmark_table, benchmark_info = None, {}

def clean_handle(text):
    """Turns a pasted Kaggle URL / command into plain 'owner/dataset-name'."""
    m = re.search(r"(?:-d\s+|datasets/)([\w\-.]+/[\w\-.]+)", text.strip())
    return m.group(1) if m else text.strip()

if RUN_BENCHMARK:
    try:
        import kagglehub
        handle = clean_handle(DATASET_HANDLE)
        print("Downloading benchmark dataset:", handle)
        folder = kagglehub.dataset_download(handle)
        csv_files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
        wanted = [f for f in csv_files if os.path.basename(f).lower() == BENCHMARK_CSV.lower()] if BENCHMARK_CSV else []
        csv_path = wanted[0] if wanted else max(csv_files, key=os.path.getsize)
        raw = pd.read_csv(csv_path)
        target_b = next((c for c in raw.columns if c.lower() in ("class", "is_fraud", "isfraud", "fraud", "label")), None)
        assert target_b is not None, f"no fraud column found in {list(raw.columns)[:10]}"
        raw = raw.dropna(subset=[target_b]).drop_duplicates()
        raw[target_b] = raw[target_b].astype(int)
        fraud_rows = raw[raw[target_b] == 1]
        legit_rows = raw[raw[target_b] == 0].sample(min((raw[target_b] == 0).sum(), max(BENCHMARK_MAX_ROWS - len(fraud_rows), 1000)), random_state=SEED)
        bench = pd.concat([fraud_rows, legit_rows]).sample(frac=1, random_state=SEED).reset_index(drop=True)
        Xb, yb = bench.drop(columns=[target_b]).select_dtypes("number"), bench[target_b]
        num_b = [c for c in Xb.columns if c != "Time"]
        def make_bench_prep():
            parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_b)]
            if "Time" in Xb.columns:
                parts.append(("hour", Pipeline([("h", FunctionTransformer(features.seconds_to_hour_features)), ("sc", StandardScaler())]), ["Time"]))
            return ColumnTransformer(parts, remainder="drop")
        Xb_tr, Xb_tmp, yb_tr, yb_tmp = train_test_split(Xb, yb, test_size=0.40, stratify=yb, random_state=SEED)
        Xb_va, Xb_te, yb_va, yb_te = train_test_split(Xb_tmp, yb_tmp, test_size=0.50, stratify=yb_tmp, random_state=SEED)
        rule_col_b = "Amount" if "Amount" in Xb.columns else num_b[0]
        print(f"Benchmark rows used: {len(bench):,} (fraud {int(yb.sum())}, {yb.mean() * 100:.2f}%) from file {os.path.basename(csv_path)}")
        exp_b = run_experiment(Xb_tr, yb_tr, Xb_va, yb_va, Xb_te, yb_te, make_bench_prep, rule_col_b, rf_trees=100)
        benchmark_table = exp_b["table"]
        benchmark_info = {"handle": handle, "file": os.path.basename(csv_path), "rows": len(bench), "fraud": int(yb.sum()),
                          "rate": float(yb.mean() * 100), "note": "All fraud rows kept, genuine rows sampled for speed (fraud share is therefore higher than in the full file)."}
        print("\nBENCHMARK RESULTS (held-out test data):")
        show(benchmark_table)
        benchmark_table.to_csv(os.path.join(DIRS["reports"], "benchmark_results.csv"), index=False)
        bundle["artifacts"]["benchmark"] = benchmark_table
        joblib.dump(bundle, model_path, compress=3)
    except Exception as error:
        print(f"Benchmark experiment skipped: {type(error).__name__}: {error}")
        print("Check DATASET_HANDLE / internet, or set RUN_BENCHMARK = False. Everything else continues.")
else:
    print("Benchmark skipped (RUN_BENCHMARK = False).")


# =====================================================================
# SECTION 11 :  TESTS  - pytest unit tests + a test table (input / expected / actual)
# =====================================================================
banner("SECTION 11: Tests")
proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                      cwd=PROJECT, capture_output=True, text=True)
pytest_output = (proc.stdout + proc.stderr).strip()
print(pytest_output[-1200:])
pytest_summary = pytest_output.splitlines()[-1] if pytest_output else "pytest produced no output"

test_rows = []
def add_test(component, what, test_input, expected, actual, passed):
    test_rows.append({"Component": component, "Test": what, "Input": test_input, "Expected": expected, "Actual": actual,
                      "Result": "PASS" if passed else "FAIL"})

small, _, _ = generate_data.generate_dataset(n_accounts=150, n_transactions=3000, seed=7)
small2, _, _ = generate_data.generate_dataset(n_accounts=150, n_transactions=3000, seed=7)
n_pat = small.loc[small[config.LABEL] == 1, config.PATTERN_COLUMN].str.replace("_stealth", "", regex=False).nunique()
rate = small[config.LABEL].mean()
add_test("Data generator", "Schema, fraud rate, patterns", "generate_dataset(150 accounts, 3000 tx, seed 7)",
         "fraud rate 1-3%, unique ids, >= 3 patterns", f"rate {rate * 100:.2f}%, unique ids {small['transaction_id'].is_unique}, {n_pat} patterns",
         0.01 <= rate <= 0.03 and small["transaction_id"].is_unique and n_pat >= 3)
add_test("Data generator", "Reproducible with a fixed seed", "same call twice", "identical tables", "identical" if small.equals(small2) else "different", small.equals(small2))

two = pd.DataFrame([dict(test_cases.make_row(), transaction_id="A", timestamp="2026-02-10 10:00:00", atm_city="Multan", atm_lat=30.1575, atm_lon=71.5249),
                    dict(test_cases.make_row(), transaction_id="B", timestamp="2026-02-10 10:30:00", atm_city="Lahore", atm_lat=31.5204, atm_lon=74.3587)])
two_f = features.add_behaviour_features(two).iloc[1]
add_test("Feature engineering", "Gap, distance and speed between two ATMs", "Multan 10:00 -> Lahore 10:30, same card",
         "30 min, 280-340 km, speed > 400 km/h", f"{two_f['minutes_since_prev']:.0f} min, {two_f['distance_from_prev_km']:.0f} km, {two_f['implied_speed_kmh']:.0f} km/h",
         abs(two_f["minutes_since_prev"] - 30) < 1e-6 and 280 < two_f["distance_from_prev_km"] < 340 and two_f["implied_speed_kmh"] > 400)

pre_test = features.build_preprocessor().fit(F[config.MODEL_COLUMNS])
unseen = F[config.MODEL_COLUMNS].head(3).copy(); unseen["atm_city"] = "Atlantis"
out_shape = pre_test.transform(unseen).shape
add_test("Preprocessing pipeline", "Unseen category and no NaN output", "3 rows with atm_city = 'Atlantis'",
         f"{len(pre_test.get_feature_names_out())} columns, no NaN", f"{out_shape[1]} columns, NaN: {bool(np.isnan(pre_test.transform(unseen)).any())}",
         out_shape[1] == len(pre_test.get_feature_names_out()) and not np.isnan(pre_test.transform(unseen)).any())

for case_id, title, overrides, expected_rules, expected_action in test_cases.RULE_CASES:
    got = rules.apply_rules(pd.DataFrame([test_cases.make_row(**overrides)])).iloc[0]
    fired = [r for r in got["rules_fired"].split(";") if r]
    action = "Approve" if got["rule_level"] == 0 else config.DECISIONS[got["rule_level"]]
    add_test("Business rules", f"{case_id}: {title}", ", ".join(f"{k}={v}" for k, v in overrides.items()) or "normal transaction",
             f"rules {expected_rules or 'none'} -> {expected_action}", f"rules {fired or 'none'} -> {action}",
             fired == expected_rules and action == expected_action)

dec_out = [int(v) for v in decision_logic.decide(np.array([0.05, 0.5, 0.95, 0.05, 0.05]), np.array([0, 0, 0, 1, 2]), 0.3, 0.9)]
add_test("Decision logic", "Score and rules combined", "scores [.05,.5,.95,.05,.05], rule levels [0,0,0,1,2], thresholds 0.3 / 0.9",
         "[0, 1, 2, 1, 2] = Approve, Review, Block, Review, Block", str(dec_out), dec_out == [0, 1, 2, 1, 2])
add_test("Decision logic", "Cost-chosen thresholds are ordered and beat 'approve all'", "validation data",
         "t_review <= t_block and cost < approve-all cost", f"t_review {t_review:.2f}, t_block {t_block:.2f}, cost {best_val_cost:,.0f}",
         t_review <= t_block and best_val_cost < decision_logic.total_cost(np.zeros(len(y_va), dtype=int), y_va.to_numpy(), costs))

sample_csv = os.path.join(DIRS["data"], "sample_upload.csv")
out_csv = os.path.join(DIRS["reports"], "sample_decisions.csv")
cli = subprocess.run([sys.executable, os.path.join(DIRS["src"], "predict.py"), "--input", sample_csv, "--output", out_csv],
                     cwd=PROJECT, capture_output=True, text=True)
if cli.returncode == 0:
    decided = pd.read_csv(out_csv)
    ok = len(decided) == len(sample_upload) and {"risk_score", "decision", "reason"} <= set(decided.columns) and decided["reason"].notna().all()
    add_test("predict.py", "Scores a CSV and writes decision + reason", f"python src/predict.py --input sample_upload.csv ({len(sample_upload)} rows)",
             "one decision and reason per row", f"{len(decided)} rows; " + ", ".join(f"{k} {v}" for k, v in decided['decision'].value_counts().items()), ok)
else:
    add_test("predict.py", "Scores a CSV and writes decision + reason", "sample_upload.csv", "exit code 0", cli.stderr[-200:], False)
add_test("pytest", "All unit tests", "python -m pytest tests -q", "all tests pass", pytest_summary, proc.returncode == 0)

test_table = pd.DataFrame(test_rows)
test_table.to_csv(os.path.join(DIRS["reports"], "test_table.csv"), index=False)
show(test_table[["Component", "Test", "Expected", "Actual", "Result"]], 40)
print(f"\n{(test_table['Result'] == 'PASS').sum()} of {len(test_table)} table checks passed | pytest: {pytest_summary}")
with open(os.path.join(DIRS["reports"], "pytest_output.txt"), "w") as f:
    f.write(pytest_output)


# =====================================================================
# SECTION 12 :  README, requirements.txt, .gitignore, notebook copy
# =====================================================================
banner("SECTION 12: Project files (README, requirements, notebook)")
from importlib import metadata

def version_of(package):
    try:
        return metadata.version(package)
    except Exception:
        return None

req_lines = [f"{p}=={version_of(p)}" if version_of(p) else p for p in
             ("pandas", "numpy", "scikit-learn", "matplotlib", "joblib", "streamlit", "plotly", "pytest", "reportlab", "kagglehub")]
with open(os.path.join(PROJECT, "requirements.txt"), "w") as f:
    f.write("\n".join(req_lines) + "\n")
with open(os.path.join(PROJECT, ".gitignore"), "w") as f:
    f.write("__pycache__/\n.pytest_cache/\n*.pyc\ndata/atm_transactions.csv\n.ipynb_checkpoints/\n")

best_row = results_table[results_table["Model"] == best_name].iloc[0]
final_row = cost_table.iloc[3]
readme = f"""# DS-505 Semester Project - Fraud and Suspicious Transaction Detection
**Scenario 8: ATM withdrawals** | Student: {STUDENT_NAME} | Roll no: {ROLL_NO}
Repository: {GIT_REPO_URL or '<paste repository link>'} | Final commit: {GIT_COMMIT_HASH or '<paste commit hash>'}

A seeded synthetic ATM-withdrawal dataset ({len(data):,} transactions, {data['account_id'].nunique():,} accounts, {data[config.LABEL].mean() * 100:.1f}% fraud)
is used to train baselines, supervised classifiers and an Isolation Forest. Model scores and 10 business rules are combined into
**Approve / Review / Block** decisions with a cost-based threshold. Level 2: **Option A - Streamlit dashboard**.
Compulsory fraud patterns: impossible travel between ATMs, repeated maximum withdrawals, withdrawals in rapid sequence.

## Folder structure
```
src/         config.py  generate_data.py  features.py  rules.py  decision.py  predict.py  dashboard.py  test_cases.py
tests/       test_project.py          (pytest unit tests)
notebooks/   run_all_colab.ipynb      (the notebook that runs everything top to bottom)
data/        atm_transactions_sample.csv, sample_upload.csv   (small samples only)
models/      atm_fraud_model.joblib
reports/     report.pdf, results/cost/rules/test tables (CSV), figures/
```

## How to run
1. `pip install -r requirements.txt` (Python 3.12)
2. Generate data + train + evaluate: run `notebooks/run_all_colab.ipynb` top to bottom (Restart and Run All). Seeds are fixed (seed = {SEED}).
3. Score new transactions: `python src/predict.py --input data/sample_upload.csv --output decisions.csv`
4. Tests: `python -m pytest tests -q`
5. Dashboard: `streamlit run src/dashboard.py`

## Required input columns for predict.py / the dashboard upload
{', '.join(config.REQUIRED_INPUT_COLUMNS)}  (transaction_id and atm_id are optional). History features are calculated per account from the rows in the file.

## Main results (held-out test data)
Best supervised model: **{best_name}** - precision {best_row['Precision']:.3f}, recall {best_row['Recall']:.3f}, F1 {best_row['F1']:.3f}, PR-AUC {best_row['PR-AUC']:.3f}.
Final system (model + rules): {int(final_row['Fraud caught'])} frauds caught, {int(final_row['Fraud missed'])} missed, total cost {int(final_row['Total cost (PKR)']):,} PKR
versus {int(cost_table.iloc[0]['Total cost (PKR)']):,} PKR when everything is approved.

## Suggested Git history (make at least 10 real commits as you work)
1. `git init` + README skeleton  2. add config.py and generate_data.py  3. add data dictionary  4. add features.py (history features)
5. EDA plots and assertions  6. preprocessing pipeline  7. baselines + supervised models  8. Isolation Forest  9. imbalance study
10. rules.py  11. decision.py + cost thresholds  12. predict.py  13. pytest tests  14. Streamlit dashboard  15. benchmark experiment  16. report.
Then: `git remote add origin <url>`, `git push -u origin main`, and write the final `git rev-parse HEAD` in this README and the report.

## Data sources and licences
Scenario data: fully synthetic (generated by src/generate_data.py) - no real customer, bank or card data.
Benchmark: Dal Pozzolo, Caelen, Johnson and Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE CIDM 2015;
dataset "Credit Card Fraud Detection" by the ULB Machine Learning Group on Kaggle ({DATASET_HANDLE}). Kaggle lists it under the Database Contents License
(DbCL) v1.0 - verify the licence on the dataset page and write the access date in the report.

## AI-assistant declaration
A generative-AI assistant (Claude, Anthropic) was used to draft code and the report skeleton. The student must list the prompts in the report and be able to explain every line.
"""
with open(os.path.join(PROJECT, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)

# copy of this notebook cell as a real notebook (works inside Colab/Jupyter)
try:
    from IPython import get_ipython
    cell_text = get_ipython().user_ns["_ih"][-1]
    assert "SECTION 0" in cell_text
    import nbformat
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_code_cell(cell_text)]
    nbformat.write(notebook, os.path.join(DIRS["notebooks"], "run_all_colab.ipynb"))
    print("Notebook copy saved: notebooks/run_all_colab.ipynb")
except Exception:
    with open(os.path.join(DIRS["notebooks"], "README.txt"), "w") as f:
        f.write("Save this Colab notebook (File > Download > .ipynb) into this folder as run_all_colab.ipynb.\n")
    print("Not running inside a notebook cell: save your Colab notebook into notebooks/ yourself (File > Download .ipynb).")


# =====================================================================
# SECTION 13 :  THE REPORT (PDF)  - every section the brief asks for, filled with your real results
# =====================================================================
banner("SECTION 13: Report PDF")
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3b57"))
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.2, leading=12.5)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=8, textColor=colors.HexColor("#444444"), spaceAfter=8)
NOTE = ParagraphStyle("Note", parent=BODY, backColor=colors.HexColor("#fff6dd"), borderPadding=4, fontSize=8.5)
TITLE = ParagraphStyle("Title", parent=styles["Title"], fontSize=22, leading=27, textColor=colors.HexColor("#1f3b57"))
USABLE = 17.0 * cm

def P(text, style=BODY):
    return Paragraph(escape(str(text)), style)

def pdf_table(frame, widths_cm=None, font=7):
    cell = ParagraphStyle("cell", fontSize=font, leading=font + 2)
    head = ParagraphStyle("head", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")
    rows = [[Paragraph(escape(str(c)), head) for c in frame.columns]]
    rows += [[Paragraph(escape("" if pd.isna(v) else str(v)), cell) for v in r] for r in frame.itertuples(index=False)]
    widths = [w * cm for w in widths_cm] if widths_cm else None
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b57")), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")])]))
    return table

def figure(name, width_cm=15.5):
    path, caption = next((p, c) for p, c in FIGURES if os.path.basename(p) == name)
    w, h = ImageReader(path).getSize()
    return [KeepTogether([Image(path, width=width_cm * cm, height=width_cm * cm * h / w), P(caption, CAP)])]

def even(n, total=USABLE / cm):
    return [total / n] * n

story = []
# ---- cover
story += [Spacer(1, 3 * cm), P("Fraud and Suspicious Transaction Detection", TITLE), Spacer(1, 0.4 * cm),
          P("Scenario 8 - ATM Withdrawals", H1), P("DS-505 Data Mining Semester Project", H2),
          P("MNS University of Agriculture, Multan", BODY), Spacer(1, 1.2 * cm),
          P(f"Student: {STUDENT_NAME}"), P(f"Roll number: {ROLL_NO}"), P(f"Date: {datetime.date.today():%d %B %Y}"),
          P(f"Git repository: {GIT_REPO_URL or '<paste repository link>'}"), P(f"Final commit hash: {GIT_COMMIT_HASH or '<paste commit hash>'}"),
          P("Level 1 (Core) + Level 2 Option A (Streamlit dashboard)"), PageBreak()]

# ---- 1 introduction
story += [P("1. Introduction and scenario", H1),
          P("An ATM network must decide, for every cash withdrawal, whether to approve it, send it for manual review or block it. "
            "Fraud such as cloned cards, card skimming and stolen cards is rare (1-3% of withdrawals) but expensive, while blocking a genuine customer "
            "who needs cash is also harmful. This project builds a transaction fraud detection system for ATM withdrawals in Python and scikit-learn: "
            "a seeded synthetic data generator with realistic fraud patterns, anomaly-detection and classification models compared with baselines, "
            "business rules, and a cost-based Approve / Review / Block decision. Evaluation uses precision, recall, F1, PR-AUC and confusion matrices because accuracy is "
            "misleading on imbalanced data."),
          P("Compulsory patterns for Scenario 8: impossible travel between ATMs, repeated maximum withdrawals, and withdrawals in rapid sequence. "
            "A fourth, common pattern (a large withdrawal at an unfamiliar ATM, as after card skimming) was added.")]

# ---- 2 data
story += [P("2. Data generation and data dictionary", H1),
          P(f"The generator (src/generate_data.py, seed {SEED}) produces {len(data):,} withdrawals by {data['account_id'].nunique():,} accounts over {config.N_DAYS} days at {len(atm_table)} ATMs in "
            f"{len(config.CITY_COORDS)} Pakistani cities; {int(data[config.LABEL].sum()):,} rows ({data[config.LABEL].mean() * 100:.2f}%) are fraud. "
            "Genuine behaviour includes home-city ATMs, pay-day peaks, limit withdrawals, legitimate trips and quick repeated withdrawals. " + LEGIT_LOOKALIKES +
            " About 0.3-0.5% of three columns were set to missing on purpose to test imputation."),
          P("Fraud patterns", H2), pdf_table(FRAUD_PATTERNS, [3.5, 5.5, 4.5, 3.5], 7),
          P("Data dictionary (raw and derived columns)", H2), pdf_table(data_dictionary[["Column", "Type", "Description", "Example", "Role"]], [3.0, 2.0, 6.0, 2.8, 3.2], 6.5)]

# ---- 3 EDA
story += [P("3. Exploratory data analysis", H1), P("Class balance", H2),
          pdf_table(balance.reset_index().rename(columns={"index": "Class", config.LABEL: "Class"}), [4, 4, 4], 8),
          P("Missing values and outliers", H2),
          pdf_table(missing[missing["Missing"] > 0].reset_index().rename(columns={"index": "Column"}), [5, 3, 3], 8), Spacer(1, 0.2 * cm),
          pdf_table(pd.DataFrame(outlier_rows), [5, 4, 3], 8),
          P("All data-quality assertions passed: at least 20,000 rows, at least 100 accounts, fraud rate 1-3%, at least 10 features of 4 types, unique ids, positive amounts, "
            "amounts within limits, coordinates inside Pakistan, under 2% missing per column, at least 3 fraud patterns, capped speed.")]
for name in ("fig1_class_balance.png", "fig2_fraud_by_hour.png", "fig3_amount_distribution.png", "fig4_implied_speed.png", "fig5_fraud_by_category.png", "fig6_velocity_features.png"):
    story += figure(name, 14 if name in ("fig2_fraud_by_hour.png", "fig3_amount_distribution.png", "fig4_implied_speed.png") else 16)

# ---- 4 preprocessing / 5 models
story += [P("4. Preprocessing", H1),
          P("History features (minutes since previous withdrawal, distance and implied speed from the previous ATM, withdrawals in 10 minutes and 1 hour, maximum-limit withdrawals "
            "in 24 hours, ratio to the customer's past average, number of past withdrawals) use only earlier transactions of the same account, so no future or label information is used. "
            "All remaining preprocessing is inside one scikit-learn ColumnTransformer that is fitted on training data only: numeric columns - median imputation and standard scaling; "
            "categorical columns - constant imputation ('Unknown') and one-hot encoding that ignores unseen values; boolean columns - cast to 0/1; timestamp - cyclical hour, weekday, weekend "
            "and night flag. The split is stratified: 60% train, 20% validation (thresholds), 20% test (final scores, never used for tuning).")]
models_df = pd.DataFrame([
    {"Model": "Baseline 1", "Type": "Baseline", "Settings": "Always predicts genuine (majority class)"},
    {"Model": "Baseline 2", "Type": "Baseline", "Settings": "Single threshold on implied_speed_kmh; threshold tuned for F1 on validation data"},
    {"Model": "Logistic Regression", "Type": "Supervised", "Settings": "max_iter=1000, class_weight=balanced"},
    {"Model": "Decision Tree", "Type": "Supervised", "Settings": "max_depth=6, min_samples_leaf=20, class_weight=balanced"},
    {"Model": "Random Forest", "Type": "Supervised", "Settings": "150 trees, min_samples_leaf=3, class_weight=balanced_subsample"},
    {"Model": "Isolation Forest", "Type": "Anomaly detector", "Settings": "200 trees, contamination = training fraud rate; trained without labels; score = -score_samples"}])
story += [P("5. Models and settings", H1), pdf_table(models_df, [3.5, 3, 10.5], 8),
          P(f"Every model's alert threshold is chosen on validation data (best F1) and then evaluated once on the test data. The best supervised model by validation PR-AUC is {best_name}; it is used as the risk score in the decision logic.")]

# ---- 6 rules
story += [P("6. Business rules", H1), P("Ten rules are implemented as code in src/rules.py. Action Block stops the withdrawal; Review sends it to an analyst. 'Times fired' and 'Fraud among fired' are measured on the whole synthetic dataset."),
          pdf_table(rules_df[["Rule", "Name", "Condition", "Action", "Reason", "False-positive risk", "Times fired", "Fraud among fired (precision %)"]], [0.9, 2.4, 3.6, 1.2, 3.1, 3.2, 1.2, 1.4], 6),
          PageBreak()]

# ---- 7 results
story += [P("7. Results (held-out test data)", H1), P("Fraud-class metrics; PR-AUC does not depend on the threshold. Accuracy is deliberately not reported."),
          pdf_table(results_table, [4.4, 1.7, 1.7, 1.4, 1.1, 1.5, 1.2, 1.0, 1.0, 1.0], 6.5)]
story += figure("fig7_pr_curves.png", 12)
story += [P("Effect of the imbalance-handling methods (Random Forest, test data)", H2), pdf_table(imbalance_table, [5.0, 1.7, 1.7, 1.4, 1.1, 1.5, 1.1, 1.0, 1.0, 1.0], 6.5),
          P(IMBALANCE_TEXT)]

# ---- 8 cost
story += [PageBreak(), P("8. Cost analysis and decision logic", H1),
          P("Decision rule: Block if a Block rule fired or the risk score >= block threshold; otherwise Review if a Review rule fired or the risk score >= review threshold; otherwise Approve."),
          pdf_table(cost_assumptions, [6, 2, 9], 8), Spacer(1, 0.2 * cm), P(THRESHOLD_TEXT),
          P("Outcomes on held-out test data", H2), pdf_table(cost_table, [3.4, 1.4, 1.3, 1.2, 1.5, 1.5, 1.6, 1.6, 1.8, 1.7], 6)]
story += [P(RULES_EFFECT_TEXT)]
story += figure("fig8_decisions_and_cost.png", 16)
story += figure("fig9_feature_importance.png", 11)

# ---- 9 benchmark
story += [P("9. Benchmark experiment on a public dataset", H1)]
if benchmark_table is not None:
    story += [P(f"The same pipeline (baselines, Logistic Regression, Decision Tree, Random Forest, Isolation Forest, validation-chosen thresholds, held-out test) was repeated on the public "
                f"dataset {benchmark_info['handle']} (file {benchmark_info['file']}): {benchmark_info['rows']:,} rows, {benchmark_info['fraud']} fraud rows ({benchmark_info['rate']:.2f}%). {benchmark_info['note']}"),
              pdf_table(benchmark_table, [4.4, 1.7, 1.7, 1.4, 1.1, 1.5, 1.2, 1.0, 1.0, 1.0], 6.5),
              P("The columns V1-V28 are anonymised PCA components, so no readable business rules can be written for this dataset; only the model pipeline is repeated.")]
else:
    story += [P("The benchmark experiment was not run in this execution (RUN_BENCHMARK = False or the download failed). Re-run with a working dataset path and insert the results here.", NOTE)]

# ---- 10 dashboard
story += [P("10. Level 2 - Option A: Streamlit dashboard", H1),
          P("The dashboard (src/dashboard.py) has four tabs: (1) enter one withdrawal and its recent history and receive the decision, risk score gauge and written reason, with preset examples for each fraud pattern; "
            "(2) upload a CSV and receive a decision and reason for every row, with counts, a chart and a download; (3) summary charts - fraud rate by hour, by ATM location type, fraud cases by city and by pattern, "
            "amount distribution; (4) model comparison, precision-recall curves, cost comparison, feature importance and the rules table."),
          P("[Insert screenshots of the four dashboard tabs here - take them from the running dashboard.]", NOTE)]

# ---- 11 tests
story += [P("11. Test table", H1), P(f"{(test_table['Result'] == 'PASS').sum()} of {len(test_table)} checks passed. pytest summary: {pytest_summary}"),
          pdf_table(test_table[["Component", "Test", "Input", "Expected", "Actual", "Result"]], [2.2, 3.1, 3.3, 3.2, 3.4, 1.4], 6),
          P("pytest output", H2), P(pytest_output[-900:], ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=7))]

# ---- 12 ethics
story += [P("12. Ethics and limitations", H1),
          P("False positives: every genuine customer who is reviewed or blocked is inconvenienced, may be left without cash, and may lose trust. Blocking is therefore limited to very strong signals "
            "(impossible travel above 900 km/h, 4+ withdrawals in 10 minutes, 5+ maximum withdrawals) and everything else goes to a human review. Customers who travel, work nights or "
            "need large cash amounts are the most exposed to false alarms."),
          P("Fairness: the model uses account tier, home city and ATM city. Such attributes can act as proxies for income or region, so error rates were compared across account tiers (table below). "
            "In production, group error rates should be monitored continuously and a quick appeal route must exist."),
          pdf_table(fairness_table, [4, 3, 4, 3, 3], 8),
          P("Limitations: the data is synthetic and the fraud patterns are simplified, so real performance would be lower; labels are known by construction; the cost values are assumptions; "
            "balance_before is not consistent over time; the split is random at transaction level (the same accounts appear in train and test), which is optimistic compared with a time-based split; "
            "fraudsters adapt, so the model and thresholds need regular retraining; real card data must be protected by privacy law and bank policy.")]

# ---- 13 problems, 14 AI, 15 conclusion, 16 references
story += [P("13. Problems faced and how they were solved", H1),
          P("[DRAFT - replace with the problems you really faced. Examples from building this version: a rule on 'amount above 3x average' flagged far too many genuine customers who take the full limit, "
            "so the factor, minimum amount and history requirement were raised; the first fraud mix was dominated by long episodes, so episode weights were rebalanced to give each pattern a similar number of rows; "
            "text columns with missing values broke the imputer until a cleaning step was added to the pipeline.]", NOTE),
          P("14. Declaration of AI-tool use", H1),
          P("Tool: Claude (Anthropic). Purpose: drafting the project code (generator, pipeline, rules, decision logic, predict.py, tests, dashboard) and the report skeleton. "
            "I reviewed, ran and tested the code and I can explain every line."),
          P("[Paste here the exact prompts you gave to the AI assistant, as required by the project rules.]", NOTE),
          P("15. Conclusion", H1),
          P(f"The best supervised model ({best_name}) reaches precision {best_row['Precision']:.2f}, recall {best_row['Recall']:.2f}, F1 {best_row['F1']:.2f} and PR-AUC {best_row['PR-AUC']:.2f} on held-out data, far above the baselines. "
            f"Combining the score with ten business rules and cost-chosen thresholds catches {int(final_row['Fraud caught'])} of {int(final_row['Fraud caught'] + final_row['Fraud missed'])} frauds in the test set and lowers the total cost from "
            f"{int(cost_table.iloc[0]['Total cost (PKR)']):,} PKR (approve everything) to {int(final_row['Total cost (PKR)']):,} PKR. Stealth fraud that looks normal remains the hardest part, which is why a human review queue stays necessary."),
          P("16. References", H1)]
refs = [
    "Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium on Computational Intelligence and Data Mining (CIDM).",
    f"ULB Machine Learning Group. Credit Card Fraud Detection (Kaggle dataset {DATASET_HANDLE}). Licence shown by Kaggle: Database Contents License (DbCL) v1.0 - verify on the dataset page. Accessed: {datetime.date.today():%d %B %Y}.",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
    "Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. IEEE International Conference on Data Mining (ICDM).",
    "Streamlit documentation: https://docs.streamlit.io",
    "Scenario data: synthetic, generated by src/generate_data.py (no real customer data)."]
story += [P("- " + r) for r in refs]

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(2 * cm, 1.1 * cm, "DS-505 Fraud Detection Project - Scenario 8: ATM withdrawals")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()

report_path = os.path.join(DIRS["reports"], "report.pdf")
SimpleDocTemplate(report_path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="DS-505 ATM Fraud Detection Report", author=STUDENT_NAME).build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print(f"Report written: {report_path} ({os.path.getsize(report_path) / 1e6:.1f} MB)")


# =====================================================================
# SECTION 14 :  ZIP FILE FOR SUBMISSION  (project folder; only small data samples)
# =====================================================================
banner("SECTION 14: Submission ZIP")
zip_path = os.path.join(WORKDIR, f"DS-505-project-{ROLL_SAFE}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for folder, _, files in os.walk(PROJECT):
        if any(skip in folder for skip in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints")):
            continue
        for file_name in files:
            full = os.path.join(folder, file_name)
            if file_name == "atm_transactions.csv" or file_name.endswith(".pyc"):
                continue
            archive.write(full, os.path.relpath(full, WORKDIR))
print(f"ZIP created: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
try:
    from google.colab import files
    files.download(zip_path)
    files.download(report_path)
except Exception:
    print("(Download both files from the Colab file panel on the left: the ZIP and reports/report.pdf)")


# =====================================================================
# SECTION 15 :  START THE DASHBOARD  (Colab built-in proxy, shown below this cell)
# =====================================================================
banner("SECTION 15: Dashboard")
if LAUNCH_DASHBOARD:
    subprocess.run(["pkill", "-f", "streamlit run"], check=False)
    time.sleep(1)
    st_log = open(os.path.join(WORKDIR, "streamlit.log"), "w")
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", os.path.join(DIRS["src"], "dashboard.py"),
                      "--server.port", "8501", "--server.headless", "true",
                      "--server.enableCORS", "false", "--server.enableXsrfProtection", "false"],
                     cwd=PROJECT, stdout=st_log, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(60):
        try:
            urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=2)
            ready = True
            break
        except Exception:
            time.sleep(1)
    if not ready:
        print("Streamlit did not start. Last log lines:\n", open(os.path.join(WORKDIR, "streamlit.log")).read()[-800:])
    else:
        print("Dashboard is running. It appears just below this line (scroll down).")
        try:
            from google.colab import output
            output.serve_kernel_port_as_iframe(8501, height="900")
        except ImportError:
            print("Not running in Colab - open http://localhost:8501 in your browser.")
print("\nALL DONE. Project folder:", PROJECT)
