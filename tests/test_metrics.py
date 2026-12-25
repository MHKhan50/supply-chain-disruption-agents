import numpy as np
import pandas as pd
import pytest

from supplywatch.metrics import alert_metrics, bias, mase, paired_bootstrap, wape


def test_wape_bias_mase():
    y, f = np.array([10, 0, 10.0]), np.array([5, 5, 10.0])
    assert wape(y, f) == 0.5
    assert bias(y, f) == 0.0
    assert mase(y, y, f) == 0.0


def test_alert_metrics_perfect_ranking():
    label = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0], bool)
    m = alert_metrics(label, label.astype(float), rate=0.2)
    assert m["auroc"] == 1.0 and m["recall_at_rate"] == 1.0 and m["precision_at_rate"] == 1.0


def test_bootstrap_interval_contains_true_difference():
    rng = np.random.default_rng(0)
    P = pd.DataFrame({"product": np.repeat(np.arange(40), 5), "y": rng.uniform(5, 15, 200)})
    P["a"] = P.y + rng.normal(0, 1, 200)
    P["b"] = P.y + rng.normal(0, 3, 200)
    lo, hi = paired_bootstrap(P, "a", "b", n=500)
    assert 0 < lo < hi
    assert paired_bootstrap(P, "a", "a", n=200) == pytest.approx([0.0, 0.0])
