from __future__ import annotations

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "data: requires the pinned source data (downloads on first run)"
    )
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


@pytest.fixture(scope="session")
def panel():
    from quietexits.panel import build_panel

    return build_panel()
