"""Shared fixtures."""

import pytest


@pytest.fixture
def model_writes(monkeypatch):
    """The answer model writes, as it did before figures were put into words by code. Production has
    no such switch: this keeps the validator, the retry and the failure handling under test."""
    from nyc_crime_rag import agent

    monkeypatch.setattr(agent, "_code_built_data", lambda *_a: None)
