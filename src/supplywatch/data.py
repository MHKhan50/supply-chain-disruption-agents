"""SupplyGraph (Wasi et al., 2024, arXiv:2401.15299; LGPL-2.1): daily sales orders, deliveries to distributors,
production and factory issues for 41 products of a Bangladeshi FMCG company, 1 Jan - 9 Aug 2023, with a product graph
(same group, sub-group, plant, storage location). Downloaded from the authors' GitHub repository; not committed."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict

import pandas as pd

REPO = "https://github.com/ciol-researchlab/SupplyGraph.git"
FILES = {"sales": "Sales Order.csv", "delivery": "Delivery To distributor.csv", "production": "Production .csv",
         "issue": "Factory Issue.csv"}


def fetch(root: str = "data") -> Path:
    p = Path(root) / "SupplyGraph"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(p)], check=True)
    return p / "Raw Dataset" / "Homogenoeus"


def load(root: str = "data") -> Dict:
    base = fetch(root)
    series = {}
    for k, f in FILES.items():
        d = pd.read_csv(base / "Temporal Data" / "Unit" / f, parse_dates=["Date"]).set_index("Date")
        series[k] = d
    nodes = pd.read_csv(base / "Nodes" / "Node Types (Product Group and Subgroup).csv")
    # POP001L12P is listed twice (two materials with one code); the series name the second one POP001L12P.1.
    dup = nodes.Node.duplicated()
    nodes.loc[dup, "Node"] = nodes.loc[dup, "Node"] + ".1"
    nodes = nodes.set_index("Node")
    return {"series": series, "nodes": nodes}


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Sum to weeks starting Monday; drop the incomplete first and last weeks."""
    w = df.resample("W-SUN").sum()
    counts = df.resample("W-SUN").size()
    return w[counts == 7]
