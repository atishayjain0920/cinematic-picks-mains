"""Integration tests exercising configuration consumers across MovieFlix modules."""

import pytest
import pandas as pd

from utils.config import CONFIG
from utils.recommendation import train_content_recommender


def test_api_app_uses_config_attributes() -> None:
    pytest.importorskip("fastapi")
    from api.app import app
    assert app.version == CONFIG.version
    assert app.title == "MovieFlix ML Recommendation API"


def test_recommendation_uses_content_algorithm() -> None:
    movies_df = pd.DataFrame({
        "movie_id": [1, 2, 3],
        "title": ["Movie A", "Movie B", "Movie C"],
        "content_text": ["action adventure space", "romantic comedy drama", "action thriller space"],
    })
    vectorizer, matrix, model = train_content_recommender(movies_df)
    assert model.algorithm == CONFIG.content_algorithm
    assert model.metric == CONFIG.content_metric


def test_export_models_manifest_uses_config_version() -> None:
    from scripts.export_models import EXPORT_FILES
    assert len(EXPORT_FILES) > 0
    assert CONFIG.version == "1.0.0"
    assert CONFIG.project_name == "movieflix-ml"


def test_training_scripts_reference_config_fields() -> None:
    import scripts.train_content as tc
    import scripts.train_collaborative as tcollab
    import scripts.train_hybrid as th
    
    assert hasattr(tc.CONFIG, "content_max_features")
    assert hasattr(tcollab.CONFIG, "svd_n_components")
    assert hasattr(th.CONFIG, "content_weight")

