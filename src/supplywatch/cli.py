"""Command line: ``supplywatch --data data --out results``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from . import data as D
from .backtest import run
from .report import figures, summarise
from .metrics import alert_metrics


def main(argv=None) -> dict:
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["reorder"]:                       # supplywatch reorder --sales ... (for a shop's own data)
        from .reorder import main as reorder_main
        reorder_main(args[1:])
        return {}
    ap = argparse.ArgumentParser(prog="supplywatch", description=__doc__ + " Shop use: supplywatch reorder --help")
    ap.add_argument("--data", default="data", help="folder for the SupplyGraph download")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--test-weeks", type=int, default=10)
    ap.add_argument("--lags", type=int, default=4)
    ap.add_argument("--cutoff", type=float, default=0.7, help="delivered/ordered below this is a shortfall")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)

    ds = D.load(a.data)
    W = {k: D.weekly(v) for k, v in ds["series"].items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = {"version": __version__, "weeks": int(len(W["sales"])), "horizons": {}}
    P1 = None
    for h in (1, 2):
        P = run(W, ds["nodes"], test_weeks=a.test_weeks, lags=a.lags, horizon=h, cutoff=a.cutoff)
        result["horizons"][str(h)] = summarise(P)
        P.to_csv(out / f"predictions_h{h}.csv.gz", index=False)
        if h == 1:
            P1 = P
    sens = {}
    for c in (0.5, 0.6, 0.7, 0.8, 0.9):
        P = run(W, ds["nodes"], test_weeks=a.test_weeks, lags=a.lags, horizon=1, cutoff=c)
        S = P[(P.y > 0) & P["logistic"].notna()]
        sens[c] = {"base_rate": float(S.short.mean()),
                   **{w: alert_metrics(S.short, S[w]) for w in ("last_week_rule", "logistic", "gbm")}}
    result["cutoff_sensitivity"] = {str(k): v for k, v in sens.items()}
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    figures(P1, result["horizons"]["1"], Path(a.figures), sens)
    print(json.dumps(result["horizons"]["1"]["forecast"], indent=1))
    return result


if __name__ == "__main__":
    main()
