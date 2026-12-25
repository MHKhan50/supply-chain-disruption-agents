import numpy as np
import pandas as pd
import pytest

from supplywatch import data as D
from supplywatch.features import build_frame


def test_weekly_keeps_only_complete_weeks():
    idx = pd.date_range("2023-01-04", "2023-01-24", freq="D")  # Wednesday .. Tuesday
    assert list(D.weekly(pd.DataFrame({"A": 1.0}, index=idx))["A"]) == [7.0, 7.0]


def _series():
    idx = pd.date_range("2023-01-01", periods=8, freq="W-SUN")
    s = pd.DataFrame({"A": np.arange(1, 9.0), "B": 10 * np.arange(1, 9.0)}, index=idx)
    return {k: s for k in ("sales", "delivery", "production", "issue")}, pd.DataFrame({"Sub-Group": ["X", "X"]}, index=["A", "B"])


@pytest.mark.parametrize("h", [1, 2, 3])
def test_lags_never_reach_the_target_week(h):
    W, nodes = _series()
    r = build_frame(W, nodes, lags=3, horizon=h).query("t == 6 and product == 'A'").iloc[0]
    assert r.y == 7
    assert r.sales_l1 == 7 - h and r.sales_l3 == 7 - h - 2
    assert r.peer_l1 == 10 * (7 - h)


def test_changing_the_future_does_not_change_features():
    W, nodes = _series()
    F1 = build_frame(W, nodes, lags=2, horizon=1)
    W2 = {k: v.copy() for k, v in W.items()}
    for v in W2.values():
        v.iloc[5:] = 999.0
    F2 = build_frame(W2, nodes, lags=2, horizon=1)
    cols = [c for c in F1 if "_l" in c]
    assert F1.loc[F1.t <= 5, cols].equals(F2.loc[F2.t <= 5, cols])


def test_bad_arguments():
    W, nodes = _series()
    with pytest.raises(ValueError):
        build_frame(W, nodes, horizon=0)
