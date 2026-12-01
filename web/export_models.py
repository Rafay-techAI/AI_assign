"""Train and export compact Pool A & Pool B models for local + Vercel hosting."""
import glob
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(OUT_DIR, exist_ok=True)


def export_a1():
    bc = load_breast_cancer(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        bc.data, bc.target, test_size=0.2, stratify=bc.target, random_state=42
    )
    y_tr_m = 1 - y_tr  # 1 = Malignant, 0 = Benign
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr_m)
    bundle = {
        "model": model,
        "features": list(bc.data.columns),
        "threshold": 0.26,
        "sample_malignant": X_te[1 - y_te == 1].iloc[0].round(4).to_dict(),
        "sample_benign": X_te[1 - y_te == 0].iloc[0].round(4).to_dict(),
    }
    p = os.path.join(OUT_DIR, "a1_breast_cancer.joblib")
    joblib.dump(bundle, p, compress=3)
    print(f"[A1] saved {os.path.getsize(p)/1024:.1f} KB")


def export_a2():
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=165)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1).drop_duplicates()
    X = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1]
    X.columns = [
        "Cement", "Blast Furnace Slag", "Fly Ash", "Water",
        "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age"
    ]
    X["water_cement_ratio"] = X["Water"] / (X["Cement"] + 1e-6)
    X["log_age"] = np.log1p(X["Age"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42
    ).fit(X_tr, y_tr)
    raw_cols = [
        "Cement", "Blast Furnace Slag", "Fly Ash", "Water",
        "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age"
    ]
    bundle = {
        "model": model,
        "raw_features": raw_cols,
        "sample": X_te[raw_cols].iloc[0].round(2).to_dict(),
        "sample_true": float(y_te.iloc[0]),
    }
    p = os.path.join(OUT_DIR, "a2_concrete.joblib")
    joblib.dump(bundle, p, compress=3)
    print(f"[A2] saved {os.path.getsize(p)/1024:.1f} KB")


def export_a3():
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=602)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1).drop_duplicates()
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=42)),
    ]).fit(X_tr, y_tr)
    bundle = {
        "model": pipe,
        "features": list(X.columns),
        "classes": list(pipe.classes_),
        "sample": X_te.iloc[0].round(4).to_dict(),
        "sample_true": str(y_te.iloc[0]),
    }
    p = os.path.join(OUT_DIR, "a3_dry_beans.joblib")
    joblib.dump(bundle, p, compress=3)
    print(f"[A3] saved {os.path.getsize(p)/1024:.1f} KB")


def export_b1():
    csv_path = glob.glob(os.path.join(REPO, "B1_Fake_Job_Postings", "data", "*.csv"))[0]
    df = pd.read_csv(csv_path).drop_duplicates()
    txt = df["title"].fillna("") + " " + df["description"].fillna("") + " " + df["requirements"].fillna("")
    X_tr, _, y_tr, _ = train_test_split(txt, df["fraudulent"], test_size=0.2, stratify=df["fraudulent"], random_state=42)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))),
        ("clf", LinearSVC(class_weight="balanced", random_state=42)),
    ]).fit(X_tr, y_tr)
    p = os.path.join(OUT_DIR, "b1_fake_jobs.joblib")
    joblib.dump(pipe, p, compress=3)
    print(f"[B1] saved {os.path.getsize(p)/1024:.1f} KB")


def export_b2():
    csv_path = glob.glob(os.path.join(REPO, "B2_Wine_Reviews", "data", "*.csv"))[0]
    df = pd.read_csv(csv_path).drop_duplicates(subset=["description", "title"]).dropna(subset=["description", "points"])
    X_tr, _, y_tr, _ = train_test_split(df["description"], df["points"], test_size=0.2, random_state=42)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, stop_words="english")),
        ("reg", Ridge(alpha=3.0)),
    ]).fit(X_tr, y_tr)
    p = os.path.join(OUT_DIR, "b2_wine_reviews.joblib")
    joblib.dump(pipe, p, compress=3)
    print(f"[B2] saved {os.path.getsize(p)/1024:.1f} KB")


def export_b3():
    csv_path = glob.glob(os.path.join(REPO, "B3_Clothing_Reviews", "data", "*.csv"))[0]
    df = pd.read_csv(csv_path).dropna(subset=["Review Text", "Rating"])
    X_tr, _, y_tr, _ = train_test_split(df["Review Text"], df["Rating"], test_size=0.2, stratify=df["Rating"], random_state=42)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, stop_words="english")),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
    ]).fit(X_tr, y_tr)
    p = os.path.join(OUT_DIR, "b3_clothing_reviews.joblib")
    joblib.dump(pipe, p, compress=3)
    print(f"[B3] saved {os.path.getsize(p)/1024:.1f} KB")


if __name__ == "__main__":
    export_a1()
    export_a2()
    export_a3()
    export_b1()
    export_b2()
    export_b3()
