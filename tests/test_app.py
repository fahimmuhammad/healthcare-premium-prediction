from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "models" / "premium_model.joblib").exists(), reason="model not trained")
def test_app_runs():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert "Estimated premium" in [m.label for m in at.metric]
    at.toggle[4].set_value(True).run()  # organ transplant
    assert not at.exception
