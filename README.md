# SupplyWatch: Demand Forecasting and Shortfall Warning on a Real FMCG Supply Chain

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128666.svg)](https://doi.org/10.5281/zenodo.25128666)
[![tests](https://github.com/MHKhan50/supply-chain-disruption-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/supply-chain-disruption-agents/actions/workflows/tests.yml)

**One and two weeks ahead, how much will each product be ordered, and which products will be under-delivered to
distributors? And do learned models or the product graph beat methods built for lumpy demand?**

Version `0.3.0` · Python 3.10+ · numpy, pandas, scikit-learn, matplotlib · CPU, about 30 seconds

## More for a shop or distributor

Besides `supplywatch reorder`, these commands work on a shop's own files (CSV or Excel); the study and its results
are unchanged.

```bash
supplywatch report --sales sales.xlsx --stock stock.csv --shop "My Shop"   # reorder list, ranges, report (EN + UR), dashboard, alert
supplywatch events --sales sales.csv            # Ramadan, week before Eid al-Fitr, Eid al-Adha: sales vs ordinary weeks
supplywatch price --weekly weekly.csv           # price elasticity and promotion lift per product
supplywatch suppliers --orders purchase_orders.csv   # lead time, lateness, on-time share, single-supplier products
supplywatch risk --headlines headlines.txt --watch "Karachi,Port Qasim,Supplier Ltd"
supplywatch transfers --stock stock_by_warehouse.csv --need need.csv   # move stock before buying more
supplywatch expiry --lots lots.csv --sales sales.csv                     # first-expiry-first-out and units at risk
```

| Part | What it does |
|---|---|
| Events | sales in Ramadan and Eid weeks as a multiple of ordinary weeks; Islamic dates from the tabular calendar (a day either way with the moon sighting) |
| Price and promotions | log-log elasticity and promotion lift by least squares, per product with at least 8 weeks |
| Ranges | next week's forecast with an 80% range from the product's own past errors |
| Suppliers | median and 90th-percentile lead time, average lateness, on-time share, expected delay; products with one supplier |
| Headline risk | headlines you supply that name a watched supplier, port, city or country together with a risk word |
| Warehouses and expiry | transfers from surplus to short warehouses; lots in expiry order with the units that will not sell in time |
| Outputs | weekly report in English and Urdu, a dashboard page, and a short alert message draft (sending is a person's choice) |

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python -m supplywatch.ui` after `pip install -e .`.
3. A page opens in your browser. Pick the task, choose your files, press **Run**. The result and every file it
   writes appear on the page, with download links.

The page runs only on your computer and needs the private link printed in the window; nothing is uploaded anywhere.
It is built from the command line, so it always offers exactly what the tool can do.

## Key findings

1. **Methods built for intermittent demand win.** SBA (Syntetos–Boylan) has the lowest error: WAPE 0.314 against
   0.347 for a 4-week mean. The 95% interval for the gain, 0.020 to 0.047, is clear of zero. TSB is close behind.
2. **Learned models lose to simple baselines on 31 weeks of data.**
   - Ridge is worse than the 4-week mean by 0.033 to 0.064 WAPE.
   - Poisson gradient boosting is worse by 0.099 to 0.167.
   - Adding the product graph (sub-group lags) makes ridge worse again.
3. **Shortfalls are partly predictable, and not from last week alone.**
   - Logistic regression on lagged orders, deliveries, production and factory issues reaches AUROC 0.79.
   - Flagging the riskiest fifth of product-weeks catches half of the under-deliveries, at 2.5 times the base-rate
     precision.
   - A rule that repeats last week's fill rate is close to chance (AUROC 0.55).
   - This ranking holds at every shortfall cut-off from 50% to 90%.

## Data

**SupplyGraph** (Wasi et al., 2024, arXiv:2401.15299; LGPL-2.1) holds real daily records for 41 products of a
Bangladeshi fast-moving consumer goods company, from 1 January to 9 August 2023:
- sales orders
- deliveries to distributors
- production
- factory issues
- a product graph (group, sub-group, plant, storage)

The data are downloaded from the authors' GitHub repository on first run and are not committed here. Days are summed
to 31 complete weeks. One product code (POP001L12P) appears twice in the node file; the second copy is mapped to the
series `POP001L12P.1`. 27% of product-weeks have no orders.

## Design

**Rolling origin.** Each of the last 10 weeks is a forecast target, which gives 410 product-weeks per horizon. For a
target week `t` at horizon `h`:
- every model is fitted only on rows whose target was known at the origin `t − h`
- every input comes from week `t − h` or earlier

The tests check this directly: they change future values and confirm that no forecast moves.

**Order forecasters (8)**

| Group | Models |
|---|---|
| Simple baselines | naive (last week), mean of last 4 weeks |
| Intermittent demand | Croston (1972), SBA (Syntetos and Boylan, 2005), TSB (Teunter, Syntetos and Babai, 2011) |
| Learned | ridge on log lags, ridge with sub-group (graph) lags, gradient boosting with Poisson loss on all signals |

Metrics:
- WAPE
- MASE against naive
- bias: total forecast minus total demand, over total demand

The interval on each difference from the 4-week mean is a paired bootstrap over products (2,000 resamples), so all
weeks of a product stay together.

**Shortfall warning.** A shortfall is a week where less than 70% of ordered units were delivered. Only product-weeks
that have orders are scored (298 of them; base rate 16.8%). Three warners are compared:
- last week's unfilled share
- logistic regression on 4 lags of the four signals
- gradient boosting on 4 lags of the four signals

Metrics are AUROC, average precision, and recall and precision when 20% of product-weeks are flagged. The cut-off is
also varied from 50% to 90%.

## Results

### Next-week orders (h = 1)

| Model | WAPE | MASE vs naive | Bias | WAPE − mean4 (95% CI) |
|---|---|---|---|---|
| naive | 0.419 | 1.000 | −0.025 | +0.052 to +0.097 |
| mean of 4 weeks | 0.347 | 0.827 | −0.043 | — |
| Croston | 0.330 | 0.786 | +0.136 | −0.041 to +0.001 |
| **SBA** | **0.314** | **0.748** | +0.080 | **−0.047 to −0.020** |
| TSB | 0.319 | 0.761 | +0.113 | −0.044 to −0.014 |
| ridge | 0.399 | 0.952 | −0.166 | +0.033 to +0.064 |
| ridge + graph | 0.415 | 0.991 | −0.151 | +0.045 to +0.083 |
| gradient boosting | 0.488 | 1.164 | −0.099 | +0.099 to +0.167 |

![WAPE by forecaster](figures/order_forecasts.png)

At two weeks ahead SBA is still the best model (WAPE 0.320 against 0.331), but its interval now includes zero
(−0.035 to +0.010). The learned models stay worse than the 4-week mean.

The two model families err in opposite directions:
- Croston-type methods over-forecast slightly (bias +8% to +14%), which suits a planner who would rather hold stock.
- The log-scale ridge under-forecasts by about 16%, because it fits the typical week and misses the large ones.

### Shortfall warning

| Warner | AUROC | Average precision | Recall at 20% flagged | Precision at 20% flagged |
|---|---|---|---|---|
| last week's unfilled share | 0.548 | 0.213 | 30% | 25% |
| **logistic regression** | **0.792** | **0.388** | **50%** | **42%** |
| gradient boosting | 0.746 | 0.345 | 44% | 37% |

![Precision-recall for shortfall warning](figures/shortfall_pr.png)

![AUROC across shortfall cut-offs](figures/shortfall_cutoff_sensitivity.png)

Two weeks ahead, logistic regression drops to AUROC 0.72 and still leads.

## What this means for a planner

- **Start from SBA or TSB, not from a learned model.** On short, lumpy histories, the smoothing that intermittent-
  demand methods do is worth more than flexible fitting. A learned forecaster needs more history, or price and
  promotion data, before it earns its place.
- **The product graph is not a free gain.** Products in one sub-group do not move together week to week here. This is
  a useful negative result for graph-based supply chain forecasting at this horizon.
- **Use the shortfall model as a ranked watch list, not as an automatic decision.** Half of the under-deliveries sit
  in the top fifth of the list, and production and factory-issue signals carry information that last week's fill
  rate does not.

## Limits

- One company, 31 weeks of history and 10 test weeks, so the intervals are wide and the ranking among the three
  Croston-type methods is not settled.
- Units rather than weight or value. There are no prices, promotions or stock levels in the data.
- The 70% shortfall cut-off is a choice. The sensitivity figure shows that the conclusions hold from 50% to 90%.
- Smoothing constants (alpha = beta = 0.1) and model settings were fixed in advance and not tuned on the test weeks.

## Run

```bash
bash scripts/run.sh                 # install, test, download data, backtest, figures
# or step by step
pip install -e ".[dev]"
pytest -q
supplywatch --data data --out results --figures figures --cutoff 0.7 --test-weeks 10
```

Outputs:
- `results/summary.json`: all metrics, both horizons, and the cut-off sensitivity
- `results/predictions_h{1,2}.csv.gz`: every forecast and warning score per product-week
- `figures/`: the three figures above

## Use it for your own shop or distributor (0.3.0)

The study's conclusion, put to work on your own sales export:

```bash
supplywatch reorder --sales sales.csv --stock stock.csv --lead-weeks 1 --review-weeks 1 --out reorder.csv
```

- `sales.csv`: `date, product, qty` (one row per sale line; other column names via `--date-col` etc.).
- `stock.csv` (optional): `product, stock`.
- Per product: weekly forecast (SBA; TSB once it has had no sales for four weeks), safety stock from its own
  one-week-ahead errors (about 95% service), reorder point and how many to order, biggest orders first.
- Each product's last 8 weeks are backtested, SBA against a 4-week mean (`backtest_wape_*`), so you can see how far to
  trust its forecast.
- Never reordered automatically: products that have stopped selling (dead stock) and products with under three weeks
  of sales. Returns (negative quantities) are not counted as demand, and the current, unfinished week is left out.

The same planner runs inside the [Masmatix Business Suite](https://github.com/MHKhan50/masmatix-business-suite) till as
its reorder report, with identical numbers (tested on both sides).

## Project layout

```
src/supplywatch/
  data.py          download and weekly aggregation of SupplyGraph
  features.py      leakage-safe lag and graph features for any horizon
  intermittent.py  Croston, SBA and TSB
  backtest.py      rolling-origin backtest of 8 forecasters and 3 shortfall warners
  metrics.py       WAPE, MASE, bias, alert metrics, product-level paired bootstrap
  report.py        summary and figures
  cli.py           the `supplywatch` command
  reorder.py       `supplywatch reorder`: reorder list from a shop's own sales export
tests/             18 tests: method correctness, metrics, no-leakage checks, end-to-end CLI on synthetic data
```

## Changelog

- **0.3.0:** `supplywatch reorder` for a shop's own sales export (forecast, safety stock, order quantity,
  per-product backtest). The study, its data and its results are unchanged.
- **0.2.0:**
  - added Croston, SBA, TSB and gradient boosting
  - added a two-week horizon, bias and average precision
  - added a last-week rule baseline for shortfalls and the cut-off sensitivity analysis
  - split the code into modules, added the `supplywatch` command, and added 18 tests including no-leakage checks
- **0.1.0:** naive, 4-week mean and ridge forecasts, and logistic shortfall warning.

## Related work

- Wasi, A. T. et al. (2024). SupplyGraph: a benchmark dataset for supply chain planning using graph neural networks.
  arXiv:2401.15299.
- Croston, J. D. (1972). Forecasting and stock control for intermittent demands. Operational Research Quarterly, 23(3).
- Syntetos, A. A. and Boylan, J. E. (2005). The accuracy of intermittent demand estimates. International Journal of
  Forecasting, 21(2).
- Teunter, R. H., Syntetos, A. A. and Babai, M. Z. (2011). Intermittent demand: linking forecasting to inventory
  obsolescence. European Journal of Operational Research, 214(3).
- Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of
  Forecasting, 22(4).

## Licence and citation

Code: MIT. See `CITATION.cff`. SupplyGraph keeps its own licence (LGPL-2.1).


## Use it as an MCP server

MCP (Model Context Protocol) is the open standard agents and AI apps use to find and call each other's tools.
`supplywatch-mcp` (or `python -m supplywatch.mcp_server`) starts supplywatch as an MCP server over stdio, with no extra packages:
its commands become tools that MUAVİN, other agents, or any MCP client can call. Commands that serve, send, publish
or delete are not offered, so a person still takes those steps. A client configuration looks like:

```json
{"mcpServers": {"supplywatch": {"command": "supplywatch-mcp"}}}
```

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
