from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from slowapi.util import get_remote_address
from app.models_registry import analyze_text

router = APIRouter()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    model: Optional[str] = "distilbert"


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100)
    model: Optional[str] = "distilbert"


@router.post("/")
def analyze_single(req: AnalyzeRequest):
    try:
        return analyze_text(req.text, req.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/batch")
def analyze_batch(req: BatchRequest):
    try:
        return {"results": [analyze_text(t, req.model) for t in req.texts], "count": len(req.texts)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
