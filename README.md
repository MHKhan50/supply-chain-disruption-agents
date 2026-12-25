# Supply Chain Disruption: Demand and Shortfall Warning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128666.svg)](https://doi.org/10.5281/zenodo.25128666)
[![tests](https://github.com/MHKhan50/supply-chain-disruption-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/supply-chain-disruption-agents/actions/workflows/tests.yml)

**One week ahead, can a planner know how much each product will be ordered, and which products will be under-delivered
to distributors?**

Version `0.1.0` · Python 3.9+ · numpy, pandas, scikit-learn · CPU, under a minute

## Data
**SupplyGraph** (Wasi et al., 2024, arXiv:2401.15299; LGPL-2.1): real daily sales orders, deliveries to distributors,
production and factory issues for 41 products of a Bangladeshi fast-moving consumer goods company, 1 January to
9 August 2023, with a product graph (group, sub-group, plant, storage). Downloaded from the authors' GitHub repository
and not committed. Days are summed to 31 complete weeks. One product code (POP001L12P) is listed twice in the node file;
the second copy matches the series `POP001L12P.1`.

## Design
Rolling origin over the last 10 weeks: for each week, train on all earlier weeks, predict that week for all 41 products
(410 product-weeks).
1. **Orders next week:** naive (last week), mean of the last 4 weeks, ridge on 4 weeks of the product's own lags (log
   scale), and the same ridge plus the mean lags of products in the same sub-group (the graph).
   Metrics: WAPE (sum of absolute errors over sum of orders) and MASE against the naive forecast.
2. **Shortfall next week:** delivered less than 70% of ordered, for product-weeks with orders. Logistic regression on
   4 weeks of lags of orders, deliveries, production and factory issues. Metrics: AUROC and recall when 20% of
   product-weeks are flagged.
Intervals: bootstrap over products.

## Results

| Orders forecast | WAPE | MASE vs naive |
|---|---|---|
| naive (last week) | 0.419 | 1.000 |
| **mean of last 4 weeks** | **0.347** | **0.827** |
| ridge, own lags | 0.399 | 0.952 |
| ridge, own + sub-group lags | 0.415 | 0.991 |

![Forecast error by method](figures/order_forecasts.png)

- Ridge minus 4-week mean, WAPE: +0.034 to +0.063 (95% interval): the learned model is **worse**.
- Adding the sub-group (graph) lags, WAPE: +0.010 to +0.022: the graph **hurts**.

| Shortfall warning | Value |
|---|---|
| product-weeks with orders | 298 |
| base rate of shortfall | 16.8% |
| AUROC | 0.791 |
| recall at 20% flagged | 50% (precision 42%) |

**What the numbers say**
1. **With 31 weeks of history, a 4-week average is the forecast to beat.** 27% of product-weeks have no orders at all,
   so the series are lumpy, and a model fitted on log values under-forecasts the large weeks. More data or a model for
   intermittent demand is needed before a learned forecaster earns its place.
2. **The product graph does not help next-week orders here.** Products in one sub-group do not move together week to
   week, so their average adds noise. This is a useful negative result for graph-based supply chain forecasting on
   this dataset at this horizon.
3. **Shortfalls are partly predictable.** Flagging the riskiest fifth of product-weeks catches half of the
   under-deliveries, about 2.5 times the base rate in precision. It works as an early warning list for a planner, not
   as an automatic decision.

**Limits.** One company, 31 weeks, 10 test weeks; the 70% shortfall cut-off is a choice (the code takes others); units
rather than weight; no promotions or prices are in the data.

## Run
```bash
bash scripts/run.sh
```
Output: `results/summary.json`.

## Related work
- Wasi et al. (2024). SupplyGraph: a benchmark dataset for supply chain planning using graph neural networks.
  arXiv:2401.15299.
- Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting.
- Croston (1972). Forecasting and stock control for intermittent demands. Operational Research Quarterly.

## Licence and citation
Code: MIT. See `CITATION.cff`. SupplyGraph keeps its own licence (LGPL-2.1).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
