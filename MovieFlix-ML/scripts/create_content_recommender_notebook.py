"""Generate the production content-based recommender notebook for MovieFlix."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "02_Production_Content_Based_Recommender.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(True),
    }


cells = [
    markdown(
        """
# MovieFlix Production Recommendation System - Version 1

This notebook builds a production-oriented content recommendation engine for **MovieFlix** using sparse TF-IDF vectors and `NearestNeighbors` with cosine distance.

The important architectural rule is simple: recommendations are computed **only when a request is made**. The notebook does **not** build an `N x N` similarity matrix, does **not** call `cosine_similarity(vectors)`, and does **not** densify sparse matrices with `toarray()`.

Version 1 is designed as the content retrieval layer of a future hybrid recommendation system.
"""
    ),
    markdown(
        """
## 1. Import Libraries

**Why this step is needed:** the system needs reliable data handling, safe parsing for list-like CSV fields, sparse text vectorization, nearest-neighbor retrieval, and artifact serialization.

**Why this approach:** `TfidfVectorizer` keeps the feature matrix sparse, and `NearestNeighbors(metric="cosine")` computes only query-time distances.

**Complexity:** imports are constant cost; later vectorization scales with total text size and recommendation lookup scales with the number of indexed movies for exact search.
"""
    ),
    code(
        """
from __future__ import annotations

import ast
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore", category=FutureWarning)

print("Python:", sys.version)
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
"""
    ),
    markdown(
        """
## 2. Configuration and Professional Project Structure

**Why this step is needed:** paths and model parameters should be centralized so this notebook can later become a script, scheduled training job, or API startup routine.

Recommended structure:

```text
MovieFlix-ML/
  datasets/      # Raw and merged CSV files
  notebooks/     # Exploration and modeling notebooks
  models/        # Serialized deployable ML objects
  artifacts/     # Processed data, reports, metrics, mappings
  scripts/       # Batch training and preprocessing entrypoints
  utils/         # Shared parsers, validators, feature helpers
  api/           # Future FastAPI/Flask recommendation service
  evaluation/    # Offline evaluation and regression checks
  src/           # Production package code as the project matures
```

**Scalability:** central configuration reduces drift when the same pipeline is run locally, in CI, or in backend infrastructure.
"""
    ),
    code(
        """
@dataclass(frozen=True)
class RecommenderConfig:
    project_root: Path = Path.cwd()
    datasets_dir: Path = Path.cwd() / "datasets"
    models_dir: Path = Path.cwd() / "models"
    artifacts_dir: Path = Path.cwd() / "artifacts"

    final_movies_filename: str = "final_movies.csv"
    tmdb_filename: str = "TMDB_movie_dataset_v11.csv"
    credits_filename: str = "credits.csv"
    keywords_filename: str = "keywords.csv"
    links_filename: str = "links.csv"
    movielens_tags_filename: str = "tags.csv"

    top_cast: int = 3
    max_features: int = 120_000
    min_df: int = 2
    max_df: float = 0.85
    ngram_range: tuple[int, int] = (1, 2)
    tfidf_dtype: type = np.float32
    default_neighbors: int = 50


CONFIG = RecommenderConfig()
CONFIG.models_dir.mkdir(parents=True, exist_ok=True)
CONFIG.artifacts_dir.mkdir(parents=True, exist_ok=True)
CONFIG
"""
    ),
    markdown(
        """
## 3. Load Datasets

**Why this step is needed:** MovieFlix has raw datasets and an already merged `final_movies.csv`. This notebook supports both paths.

**Why this is better than tutorial implementations:** it reads only required columns and avoids loading `ratings.csv` in Version 1, because collaborative filtering belongs in Phase 2.

**Memory complexity:** `O(N * selected_columns)`, not `O(all_dataset_columns)`.
"""
    ),
    code(
        """
final_movies_path = CONFIG.datasets_dir / CONFIG.final_movies_filename

if final_movies_path.exists():
    final_movies = pd.read_csv(
        final_movies_path,
        usecols=lambda col: col in {"movie_id", "id", "title", "tags", "overview", "genres", "cast", "crew", "keywords", "user_tags"},
        low_memory=False,
    )
    print("Loaded final_movies:", final_movies.shape)
else:
    final_movies = None
    print("No final_movies.csv found. Raw content datasets will be merged.")
"""
    ),
    markdown(
        """
## 4. Merge Raw Content Datasets

**Why this step is needed:** raw content is split across TMDB metadata, credits, keywords, and MovieLens tags.

**Why this approach:** TMDB ID is the movie identity. MovieLens tags are aggregated into movie-level text through `links.csv`, while ratings remain unused for this content-only V1.

**Complexity:** each merge is roughly `O(N + M)`, and aggregation keeps one row per movie.
"""
    ),
    code(
        """
def aggregate_movielens_tags(datasets_dir: Path) -> Optional[pd.DataFrame]:
    \"\"\"Aggregate MovieLens free-text tags at the TMDB movie level.\"\"\"
    tags_path = datasets_dir / CONFIG.movielens_tags_filename
    links_path = datasets_dir / CONFIG.links_filename
    if not tags_path.exists() or not links_path.exists():
        return None

    tags = pd.read_csv(tags_path, usecols=["movieId", "tag"], dtype={"movieId": "int64", "tag": "string"})
    links = pd.read_csv(links_path, usecols=["movieId", "tmdbId"], dtype={"movieId": "int64", "tmdbId": "float64"})

    tags = tags.dropna(subset=["tag"])
    links = links.dropna(subset=["tmdbId"])
    links["movie_id"] = links["tmdbId"].astype("int64")

    merged = tags.merge(links[["movieId", "movie_id"]], on="movieId", how="inner")
    return (
        merged.groupby("movie_id", as_index=False)["tag"]
        .agg(lambda values: " ".join(sorted(set(str(value) for value in values if pd.notna(value)))))
        .rename(columns={"tag": "user_tags"})
    )


def load_and_merge_raw_content(config: RecommenderConfig) -> pd.DataFrame:
    \"\"\"Load raw content datasets using only required columns.\"\"\"
    tmdb = pd.read_csv(
        config.datasets_dir / config.tmdb_filename,
        usecols=["id", "title", "overview", "genres"],
        dtype={"id": "int64", "title": "string", "overview": "string", "genres": "string"},
        low_memory=False,
    ).rename(columns={"id": "movie_id"})

    credits = pd.read_csv(
        config.datasets_dir / config.credits_filename,
        usecols=["id", "cast", "crew"],
        dtype={"id": "int64", "cast": "string", "crew": "string"},
        low_memory=False,
    ).rename(columns={"id": "movie_id"})

    keywords = pd.read_csv(
        config.datasets_dir / config.keywords_filename,
        usecols=["id", "keywords"],
        dtype={"id": "int64", "keywords": "string"},
        low_memory=False,
    ).rename(columns={"id": "movie_id"})

    movies = tmdb.merge(credits, on="movie_id", how="left").merge(keywords, on="movie_id", how="left")
    user_tags = aggregate_movielens_tags(config.datasets_dir)
    movies = movies.merge(user_tags, on="movie_id", how="left") if user_tags is not None else movies.assign(user_tags="")
    return movies


source_columns = {"overview", "genres", "cast", "crew", "keywords"}

if final_movies is not None and source_columns.issubset(final_movies.columns):
    movies_raw = final_movies.rename(columns={"id": "movie_id"}).copy()
    print("Using final_movies.csv with raw feature columns:", movies_raw.shape)
elif final_movies is not None and {"movie_id", "title", "tags"}.issubset(final_movies.columns):
    movies_raw = final_movies.copy()
    print("Using prebuilt tags from final_movies.csv:", movies_raw.shape)
else:
    movies_raw = load_and_merge_raw_content(CONFIG)
    print("Merged raw content datasets:", movies_raw.shape)

movies_raw.head(3)
"""
    ),
    markdown(
        """
## 5. Clean Data and Handle Missing Values

**Why this step is needed:** production systems need stable IDs, non-empty titles, deterministic title lookup, and empty strings instead of `NaN` text.

**Why this approach:** one row per `movie_id` is preserved, duplicate title keys are removed for deterministic API lookup, and optional fields are normalized.

**Complexity:** `O(N)` over movie rows.
"""
    ),
    code(
        """
def normalize_title(title: object) -> str:
    \"\"\"Normalize a title for case-insensitive exact lookup.\"\"\"
    if pd.isna(title):
        return ""
    return re.sub(r"\\s+", " ", str(title).strip().lower())


def clean_movie_frame(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Keep valid movie rows and normalize core fields.\"\"\"
    cleaned = df.copy()
    if "id" in cleaned.columns and "movie_id" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"id": "movie_id"})

    missing = [column for column in ["movie_id", "title"] if column not in cleaned.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cleaned = cleaned.dropna(subset=["movie_id", "title"])
    cleaned["movie_id"] = cleaned["movie_id"].astype("int64")
    cleaned["title"] = cleaned["title"].astype("string").str.strip()
    cleaned = cleaned[cleaned["title"].str.len() > 0]
    cleaned = cleaned.drop_duplicates(subset=["movie_id"], keep="first")

    for column in ["overview", "genres", "cast", "crew", "keywords", "user_tags", "tags"]:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna("").astype("string")

    cleaned["title_key"] = cleaned["title"].map(normalize_title)
    cleaned = cleaned.drop_duplicates(subset=["title_key"], keep="first").reset_index(drop=True)
    return cleaned


movies_clean = clean_movie_frame(movies_raw)
print(movies_clean.shape)
movies_clean.head(3)
"""
    ),
    markdown(
        """
## 6. Feature Engineering Helpers

**Why this step is needed:** metadata arrives as plain text, pipe-delimited strings, comma-delimited strings, and Python-list-like dictionaries.

**Why this approach:** entity names become compact tokens such as `christophernolan`, preserving identity; overview stays natural language for TF-IDF.

**Complexity:** each parser is linear in field length; full feature creation is `O(total_text_size)`.
"""
    ),
    code(
        """
TOKEN_PATTERN = re.compile(r"[^a-zA-Z0-9]+")


def safe_literal_eval(value: object) -> object:
    \"\"\"Safely parse Python-literal strings from CSV exports.\"\"\"
    if pd.isna(value):
        return []
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def compact_token(value: object) -> str:
    \"\"\"Convert an entity name into one lowercase token.\"\"\"
    if pd.isna(value):
        return ""
    return TOKEN_PATTERN.sub("", str(value).lower())


def clean_text(value: object) -> str:
    \"\"\"Normalize free text while keeping word boundaries.\"\"\"
    if pd.isna(value):
        return ""
    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def extract_names(value: object, *, key: str = "name", limit: Optional[int] = None) -> list[str]:
    \"\"\"Extract compact names from list-like metadata.\"\"\"
    parsed = safe_literal_eval(value)
    names: list[str] = []

    if isinstance(parsed, list):
        for item in parsed:
            token = compact_token(item.get(key, "")) if isinstance(item, dict) else compact_token(item)
            if token:
                names.append(token)
            if limit is not None and len(names) >= limit:
                break
        return names

    if isinstance(parsed, str):
        for part in re.split(r"[|,]", parsed):
            token = compact_token(part)
            if token:
                names.append(token)
            if limit is not None and len(names) >= limit:
                break
    return names


def extract_directors(value: object) -> list[str]:
    \"\"\"Extract director tokens from crew metadata.\"\"\"
    parsed = safe_literal_eval(value)
    if not isinstance(parsed, list):
        return []
    return [
        compact_token(item.get("name", ""))
        for item in parsed
        if isinstance(item, dict) and str(item.get("job", "")).lower() == "director" and compact_token(item.get("name", ""))
    ]


def join_tokens(tokens: Iterable[str]) -> str:
    return " ".join(token for token in tokens if token)
"""
    ),
    markdown(
        """
## 7. Create Tags

**Why this step is needed:** the recommender needs one content document per movie.

**Why this approach:** tags combine overview, genres, keywords, top cast, director, and optional user tags. Structured signals are lightly repeated to compete with long overviews.

**Memory and time complexity:** tag creation is `O(total_text_size)`. Only one final text column is passed to TF-IDF.
"""
    ),
    code(
        """
def build_tags(row: pd.Series, *, top_cast: int = 3) -> str:
    \"\"\"Build one production-friendly content document for a movie.\"\"\"
    if "tags" in row.index and isinstance(row.get("tags"), str) and row.get("tags", "").strip():
        return clean_text(row["tags"])

    overview = clean_text(row.get("overview", ""))
    genres = join_tokens(extract_names(row.get("genres", "")))
    keywords = join_tokens(extract_names(row.get("keywords", "")))
    cast = join_tokens(extract_names(row.get("cast", ""), limit=top_cast))
    director = join_tokens(extract_directors(row.get("crew", "")))
    user_tags = clean_text(row.get("user_tags", ""))

    sections = [overview, genres, genres, keywords, cast, cast, director, director, user_tags]
    return clean_text(" ".join(section for section in sections if section))


movies = movies_clean.copy()
movies["tags"] = movies.apply(build_tags, axis=1, top_cast=CONFIG.top_cast)
movies = movies[movies["tags"].str.len() > 0].reset_index(drop=True)

movies_model = movies[["movie_id", "title", "title_key", "tags"]].copy()
print("Movies ready for modeling:", movies_model.shape)
movies_model.head(5)
"""
    ),
    markdown(
        """
## 8. Lowercase and Validate

**Why this step is needed:** validation prevents empty documents and duplicate lookup keys from reaching the model.

**Why this approach:** stored processed text is already normalized, while the vectorizer also keeps lowercase normalization enabled for safety.

**Complexity:** `O(total_text_size)`.
"""
    ),
    code(
        """
movies_model["tags"] = movies_model["tags"].map(clean_text)
empty_tag_count = int((movies_model["tags"].str.len() == 0).sum())
unique_title_count = movies_model["title_key"].nunique()

print("Empty tags:", empty_tag_count)
print("Unique titles:", unique_title_count)
print("Movies:", len(movies_model))

if empty_tag_count > 0:
    movies_model = movies_model[movies_model["tags"].str.len() > 0].reset_index(drop=True)

assert len(movies_model) > 0, "No movies available for training."
assert movies_model["title_key"].nunique() == len(movies_model), "Duplicate normalized titles remain."
"""
    ),
    markdown(
        """
## 9. TF-IDF Vectorization

**Why this step is needed:** TF-IDF converts movie documents into weighted sparse vectors.

**Why TF-IDF instead of CountVectorizer:** common words are downweighted, which improves retrieval quality compared with raw counts.

**Memory complexity:** sparse CSR storage is approximately `O(non_zero_terms)`, not `O(N * vocabulary_size)`.

**Important:** no dense conversion is used.
"""
    ),
    code(
        """
tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=CONFIG.max_features,
    min_df=CONFIG.min_df,
    max_df=CONFIG.max_df,
    ngram_range=CONFIG.ngram_range,
    dtype=CONFIG.tfidf_dtype,
    sublinear_tf=True,
    norm="l2",
)

tfidf_matrix = tfidf_vectorizer.fit_transform(movies_model["tags"])

print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Sparse format:", type(tfidf_matrix).__name__)
print("Non-zero values:", tfidf_matrix.nnz)
print("Density:", tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]))
print("Approx sparse memory MB:", (tfidf_matrix.data.nbytes + tfidf_matrix.indices.nbytes + tfidf_matrix.indptr.nbytes) / 1024**2)

assert sparse.issparse(tfidf_matrix), "TF-IDF matrix must remain sparse."
"""
    ),
    markdown(
        """
## 10. Train NearestNeighbors

**Why this step is needed:** nearest-neighbor retrieval returns top-k related movies for one query movie.

**Why this approach:** exact sparse cosine search is a strong Version 1 baseline and avoids an all-pairs similarity matrix.

**Complexity:** fitting mostly stores the matrix, `O(non_zero_terms)`. Each request is exact and roughly `O(N * average_non_zero_terms)`.
"""
    ),
    code(
        """
neighbors_model = NearestNeighbors(
    n_neighbors=min(CONFIG.default_neighbors, len(movies_model)),
    metric="cosine",
    algorithm="brute",
    n_jobs=-1,
)
neighbors_model.fit(tfidf_matrix)
neighbors_model
"""
    ),
    markdown(
        """
## 11. Recommendation Function

**Why this step is needed:** the backend needs a callable interface that returns structured data.

Requirements satisfied:

- Case-insensitive search
- Missing movie handling
- Returns `movie_id`, `title`, and `similarity_score`
- Computes similarities only for the requested movie

**Scalability:** each request passes a single sparse row into `kneighbors`.
"""
    ),
    code(
        """
class MovieContentRecommender:
    \"\"\"Sparse TF-IDF + cosine nearest-neighbor movie recommender.\"\"\"

    def __init__(self, movies_df: pd.DataFrame, vectorizer: TfidfVectorizer, nn_model: NearestNeighbors, matrix: sparse.csr_matrix):
        self.movies_df = movies_df.reset_index(drop=True).copy()
        self.vectorizer = vectorizer
        self.nn_model = nn_model
        self.matrix = matrix.tocsr()
        self.title_to_index = {key: index for index, key in enumerate(self.movies_df["title_key"].tolist())}

    def find_movie_index(self, movie_name: str) -> Optional[int]:
        return self.title_to_index.get(normalize_title(movie_name))

    def suggest_titles(self, movie_name: str, limit: int = 5) -> list[str]:
        query = normalize_title(movie_name)
        if not query:
            return []
        contains = self.movies_df[self.movies_df["title_key"].str.contains(re.escape(query), na=False)]
        return contains["title"].head(limit).astype(str).tolist()

    def recommend(self, movie_name: str, top_n: int = 10) -> pd.DataFrame:
        \"\"\"Return top-N similar movies for a case-insensitive title query.\"\"\"
        if not isinstance(movie_name, str) or not movie_name.strip():
            return pd.DataFrame(columns=["movie_id", "title", "similarity_score"])

        movie_index = self.find_movie_index(movie_name)
        if movie_index is None:
            suggestions = self.suggest_titles(movie_name)
            message = f"Movie not found: {movie_name!r}."
            if suggestions:
                message += f" Did you mean one of: {suggestions}?"
            raise ValueError(message)

        neighbor_count = min(top_n + 1, len(self.movies_df))
        distances, indices = self.nn_model.kneighbors(self.matrix[movie_index], n_neighbors=neighbor_count)

        rows = []
        for distance, index in zip(distances.ravel(), indices.ravel()):
            if int(index) == movie_index:
                continue
            movie = self.movies_df.iloc[int(index)]
            rows.append({"movie_id": int(movie["movie_id"]), "title": str(movie["title"]), "similarity_score": float(1.0 - distance)})
            if len(rows) >= top_n:
                break

        return pd.DataFrame(rows, columns=["movie_id", "title", "similarity_score"])


recommender = MovieContentRecommender(movies_model, tfidf_vectorizer, neighbors_model, tfidf_matrix)
"""
    ),
    markdown(
        """
## 12. Smoke Test

**Why this step is needed:** a small test proves the notebook exposes the expected API shape.

**Why this approach:** the function returns a DataFrame suitable for APIs and evaluation scripts, not just printed titles.
"""
    ),
    code(
        """
example_title = "Inception" if "inception" in recommender.title_to_index else movies_model.iloc[0]["title"]
print("Query:", example_title)
recommender.recommend(example_title, top_n=10)
"""
    ),
    markdown(
        """
## 13. Evaluation

**Why this step is needed:** offline quality and readiness checks should exist before deployment.

Current V1 metrics:

- Catalog size
- Vocabulary size
- Sparse matrix density
- Average non-zero features per movie
- Duplicate title keys
- Empty tags

Future hybrid metrics should include Precision@K, Recall@K, NDCG@K, diversity, novelty, cold-start performance, and serving latency percentiles.

**Complexity:** these checks are lightweight and mostly `O(N)`.
"""
    ),
    code(
        """
def evaluate_content_index(movies_df: pd.DataFrame, matrix: sparse.csr_matrix) -> pd.DataFrame:
    \"\"\"Return lightweight production-readiness metrics for the content index.\"\"\"
    nonzero_per_movie = np.diff(matrix.indptr)
    return pd.DataFrame([{
        "movie_count": int(len(movies_df)),
        "vocabulary_size": int(matrix.shape[1]),
        "matrix_non_zero_values": int(matrix.nnz),
        "matrix_density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
        "avg_nonzero_features_per_movie": float(nonzero_per_movie.mean()),
        "median_nonzero_features_per_movie": float(np.median(nonzero_per_movie)),
        "empty_tags": int((movies_df["tags"].str.len() == 0).sum()),
        "duplicate_titles": int(movies_df["title_key"].duplicated().sum()),
    }])


evaluation_report = evaluate_content_index(movies_model, tfidf_matrix)
evaluation_report
"""
    ),
    markdown(
        """
## 14. Save Models and Artifacts

**Why this step is needed:** deployment needs the processed movie table, vectorizer, sparse matrix, nearest-neighbor model, and metadata.

**Why this approach:** `joblib` is appropriate for scikit-learn models and sparse matrices. The sparse matrix remains sparse on disk.

**Complexity:** save time and disk usage are linear in artifact size.
"""
    ),
    code(
        """
processed_movies_path = CONFIG.artifacts_dir / "processed_movies.pkl"
tfidf_matrix_path = CONFIG.artifacts_dir / "tfidf_matrix.joblib"
vectorizer_path = CONFIG.models_dir / "tfidf_vectorizer.pkl"
neighbors_path = CONFIG.models_dir / "nearest_neighbors_model.pkl"
metadata_path = CONFIG.artifacts_dir / "content_recommender_metadata.json"
evaluation_path = CONFIG.artifacts_dir / "content_recommender_evaluation.csv"

joblib.dump(movies_model, processed_movies_path)
joblib.dump(tfidf_matrix, tfidf_matrix_path)
joblib.dump(tfidf_vectorizer, vectorizer_path)
joblib.dump(neighbors_model, neighbors_path)
evaluation_report.to_csv(evaluation_path, index=False)

metadata = {
    "project": "MovieFlix",
    "model_version": "content-v1-tfidf-nearest-neighbors",
    "movie_count": int(len(movies_model)),
    "vocabulary_size": int(tfidf_matrix.shape[1]),
    "matrix_format": type(tfidf_matrix).__name__,
    "metric": "cosine",
    "algorithm": "brute",
    "max_features": CONFIG.max_features,
    "min_df": CONFIG.min_df,
    "max_df": CONFIG.max_df,
    "ngram_range": CONFIG.ngram_range,
    "artifacts": {
        "processed_movies": str(processed_movies_path),
        "tfidf_matrix": str(tfidf_matrix_path),
        "tfidf_vectorizer": str(vectorizer_path),
        "nearest_neighbors_model": str(neighbors_path),
        "evaluation": str(evaluation_path),
    },
}
metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

for path in [processed_movies_path, tfidf_matrix_path, vectorizer_path, neighbors_path, metadata_path, evaluation_path]:
    print(path)
"""
    ),
    markdown(
        """
## 15. Deployment Loading Example

**Why this step is needed:** a backend service should load saved artifacts without rerunning training.

**Why this approach:** the API can initialize the recommender once at startup and reuse it for many requests.

**Complexity:** startup is proportional to artifact size; each request remains one sparse nearest-neighbor query.
"""
    ),
    code(
        """
def load_content_recommender(models_dir: Path, artifacts_dir: Path) -> MovieContentRecommender:
    \"\"\"Load the saved content recommender for deployment.\"\"\"
    movies_df = joblib.load(artifacts_dir / "processed_movies.pkl")
    matrix = joblib.load(artifacts_dir / "tfidf_matrix.joblib")
    vectorizer = joblib.load(models_dir / "tfidf_vectorizer.pkl")
    nn_model = joblib.load(models_dir / "nearest_neighbors_model.pkl")
    return MovieContentRecommender(movies_df, vectorizer, nn_model, matrix)


loaded_recommender = load_content_recommender(CONFIG.models_dir, CONFIG.artifacts_dir)
loaded_recommender.recommend(example_title, top_n=5)
"""
    ),
    markdown(
        """
## 16. Future Hybrid Architecture

**Phase 2: Collaborative Filtering**

Use MovieLens ratings and later MovieFlix watch events. Start with SVD for explicit ratings, then move to implicit-feedback models once watch, click, completion, search, and like events exist.

**Phase 3: Hybrid Recommendation**

Blend:

- Content score from this notebook
- Collaborative score from user-item interactions
- Popularity score for robust cold start
- Freshness score for new titles
- Business rules such as availability, maturity rating, language, region, and subscription tier

Example first hybrid:

```text
final_score =
    0.40 * content_score +
    0.35 * collaborative_score +
    0.15 * popularity_score +
    0.10 * freshness_score
```

Weights should eventually be learned from offline experiments and online A/B tests.
"""
    ),
    markdown(
        """
## 17. Production Roadmap

**Sentence Transformers:** better semantic understanding than TF-IDF for plot summaries and tags. This is the strongest next content-quality upgrade.

**FAISS:** excellent production retrieval layer for dense embeddings at large scale.

**Annoy:** lightweight approximate nearest-neighbor retrieval, useful for simpler deployments but less flexible than FAISS/HNSW.

**HNSW:** very strong low-latency approximate nearest-neighbor retrieval for dense vectors.

**LightFM:** practical bridge toward hybrid recommendation because it combines collaborative signals with item and user features.

**Two-Tower Retrieval Models:** the best long-term target for a real streaming platform. A user tower learns user taste from behavior; an item tower learns movie embeddings. Retrieval uses FAISS/HNSW, then a ranker reorders candidates with personalization, freshness, popularity, and business constraints.

Recommended path for MovieFlix:

1. Keep this sparse TF-IDF recommender as the reliable V1 content baseline.
2. Add implicit collaborative filtering when MovieFlix has first-party behavior events.
3. Add Sentence Transformer item embeddings and FAISS/HNSW retrieval.
4. Move to a two-tower retrieval model when enough user interaction data exists.
5. Add a ranking model that blends retrieval candidates with user, item, context, and business features.

For a production movie streaming platform, the most suitable final architecture is **two-stage recommendation**: fast candidate retrieval using embeddings, followed by a personalized ranker.
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(NOTEBOOK_PATH)
    print(f"cells={len(cells)}")


if __name__ == "__main__":
    main()
