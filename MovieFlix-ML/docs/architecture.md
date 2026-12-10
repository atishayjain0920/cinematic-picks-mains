# MovieFlix ML — Production Architecture & System Design

This document details the software architecture, MLOps design, and scalability patterns powering the **MovieFlix-ML** recommendation platform.

---

## 1. Architectural Overview

MovieFlix-ML is built around clean separation of concerns, high throughput, zero-downtime serving, and modular extensibility.

```
                    +-----------------------------+
                    |    FastAPI Serving Layer    |
                    |         (api/app.py)        |
                    +--------------+--------------+
                                   |
         +-------------------------+-------------------------+
         |                                                   |
+--------v----------+                             +----------v---------+
| Recommendation    |                             |  LRU Response      |
| Strategy Engine   |                             |  Cache System      |
| (Recommendation)  |                             |   (utils/cache.py) |
+--------+----------+                             +--------------------+
         |
         +----------------+------------------+-----------------+
         |                |                  |                 |
+--------v-----+   +------v-------+   +------v------+   +------v-----+
| Content-Based|   | Collaborative|   |  Weighted   |   | Cold-Start |
| Recommender  |   | SVD Model    |   |  Hybrid     |   | Fallback   |
+--------------+   +--------------+   +-------------+   +------------+
```

---

## 2. Sequence Diagrams

### 2.1 Training Pipeline Sequence Diagram

```mermaid
sequenceDocument
sequenceDiagram
    autonumber
    participant RawData as Datasets (CSV)
    participant Prep as scripts/prepare_data.py
    participant Val as utils/validation.py
    participant FS as utils/feature_store.py
    participant TrainC as scripts/train_content.py
    participant TrainSVD as scripts/train_collaborative.py
    participant Reg as utils/model_registry.py
    participant Exp as scripts/export_models.py

    RawData->>Prep: Read streaming CSVs (TMDB, MovieLens)
    Prep->>Val: Validate schema & quality
    Val-->>Prep: Validation Passed
    Prep->>FS: Push feature table to Feature Store
    Prep->>TrainC: Execute Content Vectorizer & ANN Index
    TrainC->>Reg: Register content-v1 in Staging
    Prep->>TrainSVD: Execute SVD Matrix Factorization
    TrainSVD->>Reg: Register collaborative-v1 in Staging
    Reg->>Reg: Promote hybrid-v1 to Production
    Exp->>Exp: Export production bundle & manifest
```

### 2.2 Recommendation Serving Pipeline Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant Client as User / Frontend
    participant API as FastAPI (api/app.py)
    participant Cache as utils/cache.py
    participant Serving as utils/serving.py
    participant Engine as utils/recommendation.py
    participant Mon as utils/monitoring.py

    Client->>API: POST /recommend (movie_name, strategy, top_n)
    API->>Serving: get_recommendations()
    Serving->>Cache: Check LRU Cache
    alt Cache Hit
        Cache-->>Serving: Return cached recommendations
        Serving->>Mon: Record request (Cache Hit, Latency < 1ms)
        Serving-->>API: Return response (cached: True)
        API-->>Client: HTTP 200 OK (recommendations)
    else Cache Miss
        Serving->>Engine: recommend(strategy="hybrid")
        Engine-->>Serving: Recommendation DataFrame
        Serving->>Cache: Store result in Cache
        Serving->>Mon: Record request (Latency, p95/p99)
        Serving-->>API: Return response (cached: False)
        API-->>Client: HTTP 200 OK (recommendations)
    end
```

---

## 3. Pluggable Scalability Architecture

The system is designed so that components can be swapped without changing project structure:

- **Text Vectorization**: Abstracted by `BaseVectorizer`. Replace `TfidfVectorizerAdapter` with `SentenceTransformersAdapter` (e.g. `all-MiniLM-L6-v2`).
- **ANN Indexing**: Abstracted by `BaseIndex`. Replace `SklearnNearestNeighborsIndex` with `FaissIndexAdapter`, `AnnoyIndexAdapter`, or `HnswIndexAdapter`.
- **Collaborative Retrieval**: Abstracted by `BaseCollaborativeModel`. Plug in `LightFM` or `TwoTowerNeuralModel`.

---

## 4. MLOps Infrastructure Components

1. **Configuration (`config/*.yaml`)**: Centralized YAML files for hyperparameters, training chunks, evaluation limits, and API settings.
2. **Feature Store (`utils/feature_store.py`)**: Stores offline Parquet feature tables and online memory-mapped features for real-time inference.
3. **Model Registry (`utils/model_registry.py`)**: Manages model versioning, stage transitions (`Staging`, `Production`, `Archived`), and rollback capabilities.
4. **Data Quality Validation (`utils/validation.py`)**: Raises `DataValidationError` when critical schema or range checks fail.
5. **Experiment Tracking (`utils/experiment_tracking.py`)**: Unified adapters for MLflow and Weights & Biases.
6. **Telemetry & Monitoring (`utils/monitoring.py`)**: Real-time tracking of latency percentiles (p50, p95, p99) and error rates.
7. **Feedback Pipeline (`utils/feedback.py`)**: Ingests user interaction telemetry for offline retraining triggers.
