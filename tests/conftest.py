import pytest


@pytest.fixture(autouse=True)
def no_fast_gpu(monkeypatch):
    """The tests must not depend on the graphics card of the computer they run on ("try harder" is on with one)."""
    monkeypatch.setattr("kugiri.app.gpu.fast_gpu", lambda: False)
