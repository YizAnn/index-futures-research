# Historical aggregate results

These tables are selected aggregate exports from the frozen research. They contain no minute prices, order-level records, account identifiers beyond experimental labels, or personal information.

| File | Scope |
|---|---|
| metrics.csv | 18 account/period rows, continuous-equity metrics and completed-parent statistics; E103 = 1%, E153 = 0.5% |
| parameter_surface.csv | 50 development-period budget cells, two participation rates; C denotes the continuous-account specification |
| benchmarks.csv | Archived strategy comparisons, development and full periods |
| benchmark_intervals.csv | Matched daily-block bootstrap intervals; 20-session circular blocks, 10,000 draws, unadjusted intervals |
| forecast.csv | Prediction and reference-signal summaries by original eligibility scope |
| feature_ablation.csv | Frozen model variants and historical account results |
| execution_stress.csv | Original development-window execution scenarios; not identical to the final continuous full replay |

Monetary values are CNY; return, volatility, coverage and drawdown fields are fractions unless specified. A basis point is 0.0001. Read each table using its original scope and period. Full-period results include development, 2026 is partial, and historical data exposure prevents an independent blind-test interpretation. The public tables support comparison and plotting; the underlying daily and minute files are not redistributed. Supplemental experiments were not rerun for this release.
