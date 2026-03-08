# 🎭 Sentiment Analysis API

A production-ready REST API for real-time sentiment analysis using fine-tuned transformer models. Supports single text, batch analysis, and streaming via Server-Sent Events.

## 🚀 Features

- **Multi-class sentiment**: Positive, Negative, Neutral with confidence scores
- **Batch processing**: Analyze up to 100 texts in one request
- **Aspect-based analysis**: Detect sentiment per topic (product, service, price)
- **Multiple models**: DistilBERT (fast) / RoBERTa (accurate) switchable at runtime
- **Rate limiting & API keys**: Production-ready auth
- **Swagger UI**: Interactive docs at `/docs`

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | FastAPI |
| ML Model | HuggingFace Transformers (DistilBERT / RoBERTa) |
| Inference | PyTorch |
| Caching | Redis |
| Deployment | Docker + Railway |
| Testing | pytest |

## ⚡ Quick Start

```bash
# Clone and install
git clone https://github.com/hamzeesaid/sentiment-analysis-api
cd sentiment-analysis-api
pip install -r requirements.txt

# Run
uvicorn app.main:app --reload
```

### Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## 📡 API Reference

### `POST /api/analyze`

```json
{
  "text": "This product is absolutely amazing! Best purchase ever.",
  "model": "distilbert"
}
```

**Response:**
```json
{
  "text": "This product is absolutely amazing!",
  "sentiment": "positive",
  "confidence": 0.987,
  "scores": {
    "positive": 0.987,
    "neutral": 0.010,
    "negative": 0.003
  },
  "processing_time_ms": 42
}
```

### `POST /api/analyze/batch`

```json
{
  "texts": ["Great service!", "Terrible experience.", "It was okay."],
  "model": "roberta"
}
```

### `GET /api/models`

Returns list of available models with metadata.

## 📊 Benchmarks

| Model | Accuracy | Latency (p99) |
|-------|----------|---------------|
| DistilBERT | 91.3% | 45ms |
| RoBERTa | 94.7% | 120ms |

## 🧪 Run Tests

```bash
pytest tests/ -v --cov=app
```

## 🚢 Deploy to Railway

```bash
railway login
railway up
```

## 📄 License

MIT
