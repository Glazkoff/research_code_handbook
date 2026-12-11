# a19-replay — replay code for "The predictive value of summarization metrics for source attribution..."

Replay code for the Scientific Reports submission. The scripts recompute the paired
loss, capture and review-load estimates from the locked per-candidate predictions of the
XLSum and WikiLingua subsets of SEAHORSE; they do not retrain any model.

| file | role |
|---|---|
| `analysis.py` | primary paired log-loss / capture estimates, intervals, multiple-comparison adjustment |
| `review_load.py` | review-budget curves (precision@budget, capture@budget, half-capture workload) |
| `transfer.py` | FactPICO transfer arm and the constant-forecast control |
| `make_figure.py` | builds the two article figures from the same tables |
| `report.py` | writes the aggregate tables to disk |
| `verify.py` | checks the shipped aggregate archive (tables and figure inputs) without rerunning models |

Corpora are not redistributed: the source texts and individual labels come from the
original SEAHORSE, XLSum and WikiLingua releases. Record-level scores are available from
the corresponding author on request, subject to the terms of those releases.

Licence: MIT (see `LICENSE` at the repository root).
