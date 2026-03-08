from transformers import pipeline
from typing import Dict
import time

MODELS = {
    "distilbert": "distilbert-base-uncased-finetuned-sst-2-english",
    "roberta": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}

_pipelines: Dict[str, any] = {}


def get_pipeline(model_name: str = "distilbert"):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODELS.keys())}")
    if model_name not in _pipelines:
        _pipelines[model_name] = pipeline(
            "sentiment-analysis",
            model=MODELS[model_name],
            truncation=True,
            max_length=512,
        )
    return _pipelines[model_name]


def normalize_label(label: str) -> str:
    label = label.lower()
    if label in ("positive", "label_2", "pos"):
        return "positive"
    if label in ("negative", "label_0", "neg"):
        return "negative"
    return "neutral"


def analyze_text(text: str, model_name: str = "distilbert") -> dict:
    pipe = get_pipeline(model_name)
    start = time.perf_counter()
    results = pipe(text, top_k=None)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    scores = {normalize_label(r["label"]): round(r["score"], 4) for r in results}
    for label in ("positive", "neutral", "negative"):
        scores.setdefault(label, 0.0)

    top = max(scores, key=scores.get)
    return {
        "text": text,
        "sentiment": top,
        "confidence": scores[top],
        "scores": scores,
        "processing_time_ms": elapsed_ms,
        "model": model_name,
    }
