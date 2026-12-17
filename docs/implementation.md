# Implementation notes

## Model and timing

The direction model minimizes squared error with a ridge penalty scaled by sample size, keeping the intercept unpenalized. Training uses only available, finite and matured labels. A full session separates the latest eligible maturity from the quarter's prediction start. Quantile clipping and standardization are fitted using training observations only. The historical baseline used product ordinals in the numeric slot intended for own 15-minute return; feature ablation is reported separately rather than silently correcting the baseline.

The execution kernel consumes a precomputed plan matrix, physical-contract OHLCV, market session dates, fee schedules, multipliers, forecast risk and settlement prices. The public release contains the kernel, not the original data pipeline. The 17 plan columns are documented by the constants in `src/joint_planning/engine.py`. For a directional parent, the decision close occurs before the earliest fill; paired plans admit at their registered entry and the trailing leg depends on actual leading-leg fills.

## Execution and accounting

- The capacity per physical contract and bar is floor(volume / divisor); orders compete for that capacity.
- Cash, existing margin and pending reservations jointly constrain approvals. The two sleeves are separately budgeted.
- Projected direction risk enumerates possible signed exposure vertices and checks product-level bounds before filling.
- The kernel tracks physical FIFO ownership, same-day/previous-day close offsets, open-position marks, settlement and message costs. The historical rates are dated simulation assumptions, not a current broker quote.
- The independent reference functions reconstruct daily account changes and completed-parent cohorts; a completed-parent P&L sum need not equal continuous account P&L when positions remain or non-completed orders incur costs.

## Public code and tests

The core modules are extracted from the frozen course implementation. The original feature-name configuration and fee-date boundary are reduced to standalone public constants. No original data loader, archive metadata, raw quotes, private repository links, personal identifiers, order ledger or fitted model snapshot is included.

Run `NUMBA_DISABLE_JIT=1 python -m pytest -q tests` to check the core with artificial inputs. The synthetic market test executes the actual original matching kernel with one artificial physical contract, an entry after the decision bar, a one-lot-per-minute capacity and final liquidation. It checks lot conservation and an independent cost/P&L bridge. The interpreted-mode checks are distinct from the original private full-chain replay. A first JIT compilation of the full kernel did not finish within the current public-release test time budget.

## Historical evidence

The archived course strategy was replayed from its original input in a clean Python 3.10.19 environment before submission and again after local storage cleanup: 44 account arrays matched the frozen originals, 18 evaluation periods and 8 original tests passed. Those receipts apply to the private complete pipeline, not a claim that this public subset alone reproduces historical performance. Supplemental parameter surfaces, benchmarks, ablations and execution stress are archived experiments, not new runs.

The minute bars do not identify order-book queue position or market impact. The research uses an assumed 18% margin rate and historical costs, not real customer margin requirements or live brokerage records. The data are restricted to their original research context. This public repository contains only source excerpts, aggregate research outputs and synthetic inputs; no redistribution of the source market archive is intended.
