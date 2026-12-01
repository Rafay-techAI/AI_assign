import os
from functools import lru_cache
from typing import Dict, Any
import httpx
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_HTML = os.path.join(BASE_DIR, "static", "index.html")

app = FastAPI(title="AI-101 ML Assignment — AbdulRafay (70174782)")


@lru_cache(maxsize=8)
def load_model(filename: str):
    return joblib.load(os.path.join(MODELS_DIR, filename))


class FeaturesPayload(BaseModel):
    features: Dict[str, float]


class TextPayload(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
def home():
    with open(STATIC_HTML, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "hf_token_configured": bool(os.environ.get("HF_TOKEN")),
        "models_loaded": sorted(os.listdir(MODELS_DIR)) if os.path.isdir(MODELS_DIR) else [],
    }


@app.get("/api/samples")
def get_samples():
    a1 = load_model("a1_breast_cancer.joblib")
    a2 = load_model("a2_concrete.joblib")
    a3 = load_model("a3_dry_beans.joblib")
    return {
        "A1": {"malignant": a1["sample_malignant"], "benign": a1["sample_benign"], "features": a1["features"]},
        "A2": {"sample": a2["sample"], "true_mpa": a2["sample_true"], "features": a2["raw_features"]},
        "A3": {"sample": a3["sample"], "true_class": a3["sample_true"], "features": a3["features"]},
    }


@app.post("/api/predict/a1")
def predict_a1(payload: FeaturesPayload):
    b = load_model("a1_breast_cancer.joblib")
    row = pd.DataFrame([[payload.features[c] for c in b["features"]]], columns=b["features"])
    prob = float(b["model"].predict_proba(row)[0, 1])
    pred = "Malignant" if prob >= b["threshold"] else "Benign"
    return {"prediction": pred, "malignant_probability": round(prob, 4), "threshold": b["threshold"]}


@app.post("/api/predict/a2")
def predict_a2(payload: FeaturesPayload):
    b = load_model("a2_concrete.joblib")
    row = pd.DataFrame([[payload.features[c] for c in b["raw_features"]]], columns=b["raw_features"])
    row["water_cement_ratio"] = row["Water"] / (row["Cement"] + 1e-6)
    row["log_age"] = np.log1p(row["Age"])
    pred = float(b["model"].predict(row)[0])
    return {"predicted_strength_mpa": round(pred, 2)}


@app.post("/api/predict/a3")
def predict_a3(payload: FeaturesPayload):
    b = load_model("a3_dry_beans.joblib")
    row = pd.DataFrame([[payload.features[c] for c in b["features"]]], columns=b["features"])
    pred = str(b["model"].predict(row)[0])
    probs = b["model"].predict_proba(row)[0]
    top = sorted(zip(b["classes"], [round(float(p), 4) for p in probs]), key=lambda x: -x[1])[:3]
    return {"predicted_class": pred, "top_3": [{"class": c, "prob": p} for c, p in top]}


@app.post("/api/predict/b1")
def predict_b1(payload: TextPayload):
    pipe = load_model("b1_fake_jobs.joblib")
    pred = int(pipe.predict([payload.text])[0])
    margin = float(pipe.decision_function([payload.text])[0])
    return {"prediction": "Fraudulent (FAKE)" if pred == 1 else "Legitimate (REAL)", "decision_margin": round(margin, 4)}


@app.post("/api/predict/b2")
def predict_b2(payload: TextPayload):
    pipe = load_model("b2_wine_reviews.joblib")
    pred = float(pipe.predict([payload.text])[0])
    return {"predicted_points": round(pred, 2)}


@app.post("/api/predict/b3")
def predict_b3(payload: TextPayload):
    pipe = load_model("b3_clothing_reviews.joblib")
    pred = int(pipe.predict([payload.text])[0])
    probs = pipe.predict_proba([payload.text])[0]
    return {
        "predicted_rating": f"{pred} / 5 stars",
        "class_probabilities": {str(cls): round(float(p), 4) for cls, p in zip(pipe.classes_, probs)},
    }


def _hf_headers() -> Dict[str, str]:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise HTTPException(
            status_code=503,
            detail="HF_TOKEN is not set. Add HF_TOKEN in Vercel Environment Variables (or local shell) to run live Pool C inference.",
        )
    return {"Authorization": f"Bearer {tok}"}


@app.post("/api/predict/c1")
async def predict_c1(payload: TextPayload):
    headers = _hf_headers()
    url = "https://router.huggingface.co/hf-inference/models/Helsinki-NLP/opus-mt-en-ur"
    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post(url, headers=headers, json={"inputs": payload.text})
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=f"HF API error: {r.text}")
    data = r.json()
    out = data[0]["translation_text"] if isinstance(data, list) and data else str(data)
    return {"urdu_translation": out, "model": "Helsinki-NLP/opus-mt-en-ur"}


@app.post("/api/predict/c2")
async def predict_c2(payload: TextPayload):
    headers = _hf_headers()
    url = "https://router.huggingface.co/hf-inference/models/google-t5/t5-small"
    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post(url, headers=headers, json={"inputs": f"summarize: {payload.text}"})
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=f"HF API error: {r.text}")
    data = r.json()
    out = data[0].get("summary_text") or data[0].get("generated_text") if isinstance(data, list) and data else str(data)
    return {"summary": out, "model": "google-t5/t5-small"}


@app.post("/api/predict/c3")
async def predict_c3(file: UploadFile = File(...)):
    headers = _hf_headers()
    img_bytes = await file.read()
    url = "https://router.huggingface.co/hf-inference/models/Salesforce/blip-image-captioning-base"
    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post(url, headers=headers, content=img_bytes)
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=f"HF API error: {r.text}")
    data = r.json()
    out = data[0].get("generated_text") if isinstance(data, list) and data else str(data)
    return {"caption": out, "model": "Salesforce/blip-image-captioning-base"}
