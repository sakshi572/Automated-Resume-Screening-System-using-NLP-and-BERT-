"""Shared pytest fixtures using an isolated temporary SQLite database."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_screening.db"
    # Use TF-IDF fallback in API unit tests so tests stay fast (<1s)
    app = create_app(db_path=db_file, force_tfidf=True, auto_load_models=False)
    with TestClient(app) as test_client:
        yield test_client
