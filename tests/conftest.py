import importlib
import os
from pathlib import Path

import pytest


@pytest.fixture
def official_cache():
    cache = Path(__file__).resolve().parents[1] / ".cache/official_dico_nli"
    if not (cache / "evaluation_functions/scorer.py").is_file():
        if os.environ.get("DICO_REQUIRE_OFFICIAL") == "1":
            pytest.fail("Official scorer required: run make fetch-data first.")
        pytest.skip("Run make fetch-data to enable official integration tests.")
    return cache


@pytest.fixture
def official_scorer(official_cache, monkeypatch):
    monkeypatch.syspath_prepend(str(official_cache))
    return importlib.import_module("evaluation_functions.scorer").score_files
