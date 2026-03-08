from fastapi import APIRouter
from app.models_registry import MODELS

router = APIRouter()


@router.get("/")
def list_models():
    return {
        "models": [
            {"name": k, "hf_model": v, "description": _desc(k)}
            for k, v in MODELS.items()
        ]
    }


def _desc(name):
    return {
        "distilbert": "Fast, lightweight — best for real-time use",
        "roberta": "Higher accuracy — best for batch/offline",
    }.get(name, "")
