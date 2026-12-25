from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def source_package(monkeypatch):
    # The pytest console script need not put an uninstalled checkout on sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
