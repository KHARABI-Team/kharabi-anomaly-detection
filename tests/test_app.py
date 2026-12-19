"""Every page of the Streamlit app renders without an exception."""
import pytest

from src import registry

pytestmark = pytest.mark.skipif(not registry.list_models(), reason="needs at least one saved model")
PAGES = ["views/batch.py", "views/live.py", "views/teach.py", "views/models.py", "views/dashboard.py", "views/about.py"]


def test_all_pages_render(tmp_path, monkeypatch):
    monkeypatch.setenv("KHARABI_DB", str(tmp_path / "app.db"))
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app/app.py", default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    for p in PAGES:
        at.switch_page(p).run()
        assert not at.exception, (p, at.exception)
