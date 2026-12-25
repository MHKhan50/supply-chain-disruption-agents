import numpy as np
import pytest

from supplywatch.intermittent import croston, tsb


def test_constant_demand_is_recovered():
    y = np.full(20, 4.0)
    assert croston(y) == pytest.approx(4.0)
    assert tsb(y) == pytest.approx(4.0)


def test_croston_rate_for_regular_intermittent_demand():
    # 6 units every third week: the long-run rate is 2 per week.
    assert croston(np.array([6.0, 0, 0] * 30), alpha=0.2) == pytest.approx(2.0, rel=0.05)


def test_sba_scales_croston_down():
    y = np.array([0, 5, 0, 0, 7, 0, 3, 0, 0, 0, 6.0])
    assert croston(y, alpha=0.2, sba=True) == pytest.approx(croston(y, alpha=0.2) * 0.9)


def test_tsb_decays_after_demand_stops_but_croston_does_not():
    y = np.array([5.0] * 10 + [0.0] * 15)
    assert tsb(y) < 0.5 * 5.0
    assert croston(y) == pytest.approx(5.0)


def test_no_demand_gives_zero():
    assert croston(np.zeros(8)) == 0.0 and tsb(np.zeros(8)) == 0.0
