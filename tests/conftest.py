"""Shared test setup.

Meaning search (fastsub.dense) is switched off for every test unless a test
opts in with a stand-in encoder: with the [dense] extra installed, `fastsub
setup --yes` would otherwise download a model and encode the vocabulary.
"""

import pytest


@pytest.fixture(autouse=True)
def _no_real_dense(monkeypatch):
    from fastsub import dense
    monkeypatch.setattr(dense, "deps_available", lambda: False)
