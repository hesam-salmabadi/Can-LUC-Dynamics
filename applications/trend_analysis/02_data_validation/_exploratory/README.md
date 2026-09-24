# Exploratory, not cited

These produced no table or figure in the manuscript. They are kept because each
answers a question that could return, not because anything depends on them.

| Script | Question it answered |
|---|---|
| `01_plot_timeseries_tracking.py` | Do the products track each other through time at all? |
| `02_compare_classes_bar.py` | How do the class totals compare beyond cropland? |
| `03_statistical_error_tables.py` | Superseded by `07_product_intercomparison.py`, which reports the same errors area-weighted as well as unweighted. |
| `04_compare_scatter.py` | Product against product, by class. |
| `05_plot_greenhouses.py` | Greenhouse area over time. Class 6 is folded into Other everywhere downstream, so this is informational only. |
| `08_perimeter_area.py` | Is a product's cropland bias related to how fragmented its fields are? Only ever run for ACI 2021. |
| `09_plot_fragmentation.py` | Plots the above. Inconclusive on one product-year. |

The live validation scripts are `06`, `07` and `10` in the parent directory;
between them they produce Tables 5, 6, 7, 8 and A.3 and four manuscript figures.
