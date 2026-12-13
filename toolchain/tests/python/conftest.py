"""Shared fixtures; tests needing the compiled core (`make python`) or hl_count skip without them."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def graph():
    from heterollm.explorer import Graph
    from toy import mpp_describe
    return Graph(mpp_describe())


@pytest.fixture
def core():
    try:
        import heterollm._C  # noqa: F401
    except ImportError:
        pytest.skip("compiled core not built (make python)")
    import heterollm
    return heterollm


@pytest.fixture
def hl_count():
    from heterollm.explorer.counts import find_hl_count
    try:
        return find_hl_count()
    except FileNotFoundError:
        pytest.skip("hl_count not built (make count)")
