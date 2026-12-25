import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy():
    """Six products in two sub-groups, 30 weeks of lumpy demand with occasional under-delivery."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-08", periods=30, freq="W-SUN")
    prods = [f"P{i}" for i in range(6)]
    sales = pd.DataFrame(rng.poisson(5, (30, 6)) * (rng.random((30, 6)) > 0.3), index=idx, columns=prods).astype(float)
    ratio = np.where(rng.random((30, 6)) < 0.2, 0.4, 1.0)
    W = {"sales": sales, "delivery": sales * ratio, "production": sales * 1.1, "issue": sales * 0.9}
    nodes = pd.DataFrame({"Sub-Group": ["A", "A", "A", "B", "B", "B"]}, index=prods)
    return W, nodes
