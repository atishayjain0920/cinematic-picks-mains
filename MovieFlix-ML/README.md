# MovieFlix ML — Production Recommendation Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Architecture: Production Grade](https://img.shields.io/badge/architecture-production--grade-success.svg)]()

MovieFlix-ML is an enterprise-grade recommendation engine built with content-based filtering, SVD matrix factorization, weighted hybrid scoring, Feature Store, Model Registry, FastAPI serving, and comprehensive MLOps telemetry.

---

## 🛠️ Quick Start & Installation

```bash
# Clone and enter workspace
git clone https://github.com/atishayjain0920/cinematic-picks-mains.git MovieFlix-ML
cd MovieFlix-ML

# Install dependencies
pip install -r requirements.txt
```

---

## ⚙️ Configuration System (`config/`)

All hyperparameters, paths, and limits are configurable via YAML:
- `config/config.yaml`: Core filesystem paths and project settings.
- `config/training.yaml`: Ingestion chunk sizes and memory parameters.
- `config/model.yaml`: Vectorizer max features, SVD components, and hybrid weights.
- `config/evaluation.yaml`: Sample sizes and metric thresholds.
- `config/api.yaml`: FastAPI host, port, and LRU cache TTL.

---

## 🚀 Training & Pipeline Scripts

Execute the end-to-end training and export pipeline using standard Python scripts:

```bash
# 1. Ingest, clean, validate, and convert raw datasets to Parquet
python scripts/prepare_data.py

# 2. Train sparse TF-IDF and NearestNeighbors content model
python scripts/train_content.py

# 3. Train SVD matrix factorization on MovieLens ratings
python scripts/train_collaborative.py

# 4. Train & validate weighted hybrid ranker
python scripts/train_hybrid.py

# 5. Execute offline evaluation across 8 metrics
python scripts/evaluate.py

# 6. Export production bundle with manifest checksums
python scripts/export_models.py

# 7. Run vectorizer benchmark suite
python scripts/benchmark.py
```

---

## 🌐 FastAPI Serving Layer

Launch the production API server:

```bash
python api/app.py
```

API Endpoints:
- `GET /health`: Health status and RAM memory usage.
- `POST /recommend`: High-throughput recommendations with LRU caching.
- `POST /feedback`: Interaction telemetry ingestion.
- `GET /metrics`: Latency percentiles (p50/p95/p99) and telemetry report.
- `GET /models`: Production Model Registry status.

---

## 🧪 Running Unit Tests

```bash
pytest --verbose
```

---

## 📖 Architecture & Documentation

For complete architectural details, sequence diagrams, and MLOps design, see [docs/architecture.md](docs/architecture.md).
