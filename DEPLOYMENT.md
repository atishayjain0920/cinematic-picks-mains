# MovieFlix Deployment & Operations Guide

## 1. System Architecture

- **Frontend (`src/`):** React 18 + TypeScript + React Query. Communicates exclusively with Express (`VITE_API_URL`, normalized to strip trailing `/api`). Never embeds TMDB or ML keys.
- **Backend (`backend/server.cjs`):** Node.js + Express + MongoDB. Authenticates JWTs, derives collision-resistant numeric `mlUserId` (`1_000_000_000 + 48-bit SHA-256(mongoId)`), proxies TMDB requests server-side, enforces CORS & rate limiting, and communicates with FastAPI via `ML_SERVICE_URL` + `X-Internal-Key`.
- **ML Service (`MovieFlix-ML/api/app.py`):** Python + FastAPI. Preloads `hybrid-v2` and catalog arrays on startup (`lifespan`), hydrates `FeatureStore` (`57,116` movies), caches responses in a thread-safe LRU+TTL cache with per-user invalidation, and persists validated feedback to `datasets/feedback/user_feedback.jsonl`.

## 2. Startup Order & Commands

1. **MongoDB:** Ensure `MONGO_URI` is reachable.
2. **FastAPI ML Service (port `8000`):**
   ```bash
   cd MovieFlix-ML
   uvicorn api.app:app --host 0.0.0.0 --port 8000
   ```
   Readiness check: `GET http://127.0.0.1:8000/health` (`warmed_up: true`).
3. **Express Backend (port `4000`):**
   ```bash
   npm run dev:backend
   ```
   Readiness check: `GET http://localhost:4000/api/health` (`ok: true`, `ml.status: "healthy"`).
4. **Frontend (dev `8080`, prod `dist/`):**
   ```bash
   npm run build
   npm run preview
   ```
   *(Or run all 3 locally with `npm run dev:all`.)*

## 3. API Endpoints

- **Express Public/Auth APIs:**
  - `POST /api/auth/signup`, `POST /api/auth/signin`, `POST /api/auth/google`
  - `GET /api/recommendations/for-you` (`cold_start` for guests, `sparse_user` for 1–4 interactions, `hybrid` for 5+ interactions)
  - `GET /api/recommendations/because-you-watched` (JWT required)
  - `GET /api/recommendations/similar/:tmdbId`, `/trending`, `/popular`, `/cold-start`
  - `POST /api/recommendations/feedback` (JWT required; actions: `like`, `dislike`, `not_interested`, `watched`, `watchlist`)
  - `GET /api/tmdb/*` (server-side TMDB proxy)
- **FastAPI Internal APIs (require `X-Internal-Key` when `ML_INTERNAL_API_KEY` is set):**
  - `GET /health`, `GET /metrics`, `GET /models`
  - `POST /recommend`, `POST /feedback`, `POST /cache/invalidate/{user_id}`

## 4. Environment Variables

See `.env.example` for the full template (never commit `.env`):
- `MONGO_URI`, `JWT_SECRET` (strong 32+ char secret in production), `GOOGLE_CLIENT_ID`
- `PORT`, `NODE_ENV`, `CORS_ORIGINS`, `RATE_LIMIT_WINDOW_MS`, `RATE_LIMIT_MAX_REQUESTS`
- `TMDB_API_KEY`, `TMDB_TIMEOUT_MS`
- `ML_SERVICE_URL`, `ML_REQUEST_TIMEOUT_MS`, `ML_INTERNAL_API_KEY`
- `VITE_API_URL`, `VITE_GOOGLE_CLIENT_ID`

## 5. Model Artifacts, Retraining & Rollback

- **Active Production Artifacts (`hybrid-v2`):**
  - `MovieFlix-ML/models/collaborative/{collaborative_bundle.pkl, svd_model.pkl, user_factors.npy, movie_factors.npy}`
  - `MovieFlix-ML/models/hybrid/hybrid_model.pkl`
  - `MovieFlix-ML/models/content/{movie_vectors.npz, nearest_neighbors.pkl}`
  - `MovieFlix-ML/models/vectorizers/tfidf_vectorizer.pkl`
  - `MovieFlix-ML/datasets/processed/processed_movies.pkl`
  - `MovieFlix-ML/models/registry/registry_manifest.json`
- **Offline Feedback Retraining:** Preprocess `user_feedback.jsonl` via `FeedbackPipeline.preprocess_feedback()`, run `python MovieFlix-ML/scripts/evaluate.py` to verify held-out metrics, and promote only after validation.
- **Rollback to `hybrid-v1`:** Copy `MovieFlix-ML/models_backup_phase1/*` into `MovieFlix-ML/models/`, set `stages.Production` to `"hybrid-v1"` in `registry_manifest.json`, and restart FastAPI.
