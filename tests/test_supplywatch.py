import numpy as np
import pandas as pd

from supplywatch import data as D
from supplywatch.run import frame, wape


def test_weekly_drops_partial_weeks():
    idx = pd.date_range("2023-01-04", "2023-01-24", freq="D")   # Wed .. Tue
    w = D.weekly(pd.DataFrame({"A": 1.0}, index=idx))
    assert list(w["A"]) == [7.0, 7.0]


def test_wape():
    assert wape(np.array([10, 0, 10]), np.array([5, 5, 10])) == 0.5


def test_frame_lags_and_peers():
    idx = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    s = pd.DataFrame({"A": [1, 2, 3, 4, 5, 6.], "B": [10, 20, 30, 40, 50, 60.]}, index=idx)
    W = {k: s for k in ("sales", "delivery", "production", "issue")}
    nodes = pd.DataFrame({"Sub-Group": ["X", "X"]}, index=["A", "B"])
    F = frame(W, nodes)
    r = F[(F.t == 4) & (F["product"] == "A")].iloc[0]
    assert r.y == 5 and r.sales_l1 == 4 and r.sales_l4 == 1 and r.peer_l1 == 40
