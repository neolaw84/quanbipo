"""Package-level smoke tests."""

import quanbipo
import quanbipo.data
import quanbipo.analysis


def test_module_import():
    assert quanbipo is not None


def test_version_string():
    assert isinstance(quanbipo.__version__, str)
    assert len(quanbipo.__version__) > 0


def test_data_module():
    assert hasattr(quanbipo.data, "download")
    assert hasattr(quanbipo.data, "update")


def test_analysis_module():
    assert hasattr(quanbipo.analysis, "sma")
    assert hasattr(quanbipo.analysis, "ema")
    assert hasattr(quanbipo.analysis, "rsi")
