# Example: a shop's reorder list

`shop_sales.csv` is six months of invented daily sales for three products (rice sells steadily, oil sells fast, tea
sells on about half the days). `shop_stock.csv` is what is on the shelf.

```bash
supplywatch reorder --sales examples/shop_sales.csv --stock examples/shop_stock.csv --lead-weeks 1 \
  --today 2026-12-01 --out out/reorder.csv
```

Expected (`expected_reorder.csv`): order about 129 bottles of oil and 50 bags of rice; tea has enough stock.
`--today` fixes the planning date so the example gives the same answer whenever it is run; leave it out for a
real export.
