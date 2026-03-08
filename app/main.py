from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.routes import analyze, models

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Sentiment Analysis API",
    description="Real-time sentiment analysis using fine-tuned transformer models",
    version="1.0.0",
    docs_url="/docs",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router, prefix="/api/analyze", tags=["analyze"])
app.include_router(models.router, prefix="/api/models", tags=["models"])


@app.get("/health")
def health():
    return {"status": "ok"}
