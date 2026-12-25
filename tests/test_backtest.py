import json

import numpy as np
import pytest

from supplywatch import cli
from supplywatch.backtest import FORECASTERS, WARNERS, run
from supplywatch.report import summarise


@pytest.mark.parametrize("h", [1, 2])
def test_backtest_shapes_and_ranges(toy, h):
    W, nodes = toy
    P = run(W, nodes, test_weeks=6, horizon=h)
    assert len(P) == 36 and P.t.nunique() == 6
    for m in FORECASTERS:
        assert (P[m] >= 0).all() and np.isfinite(P[m]).all()
    for w in WARNERS:
        assert P[w].between(0, 1).all()


def test_forecasts_do_not_see_the_test_week(toy):
    """Poison the last week's targets: forecasts for that week must not move."""
    W, nodes = toy
    P1 = run(W, nodes, test_weeks=3)
    W2 = {k: v.copy() for k, v in W.items()}
    W2["sales"].iloc[-1] = 1e6
    P2 = run(W2, nodes, test_weeks=3)
    last = P1.t.max()
    for m in FORECASTERS:
        assert np.allclose(P1.loc[P1.t == last, m], P2.loc[P2.t == last, m]), m


def test_summary_and_cli(toy, tmp_path, monkeypatch):
    W, nodes = toy
    monkeypatch.setattr(cli.D, "load", lambda root: {"series": W, "nodes": nodes})
    monkeypatch.setattr(cli.D, "weekly", lambda df: df)
    res = cli.main(["--out", str(tmp_path / "r"), "--figures", str(tmp_path / "f"), "--test-weeks", "6"])
    s = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert s == json.loads(json.dumps(res))
    assert set(s["horizons"]) == {"1", "2"} and len(s["cutoff_sensitivity"]) == 5
    assert (tmp_path / "f" / "order_forecasts.png").exists()
    assert summarise(run(W, nodes, test_weeks=6))["shortfall"]["rows"] > 0
