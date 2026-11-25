# Kronos full-window inference review

This experimental Rust/CUDA backend accelerates 1,024 forecast paths when the input history already fills Kronos's context window. It computes each shifted historical prefix once and shares it across paths. The package ports the upstream model and tokenizer inference code and uses their published checkpoint files.

On one synthetic input, an RTX 3060 Ti, FP32, a 512-candle history and a 15-step forecast, the native backend took **1.26 seconds**. The upstream code in PR #393 took **26.47 seconds** with cache requested and fell back to its uncached route. That is approximately **21.0×** for this single measured case. All 1,024 paths were within the project’s comparison tolerance, and same-seed replay within the native backend was exact. Outputs were not bit-identical to the reference. [Benchmark receipt](runtime/benchmarks/BENCHMARK.json)

The broader RTX 4090 Laptop GPU test covered Mini, Small and Base over three generated histories per model. A full rerun verified continuous AC power. Of 9,216 paths, one Base path exceeded tolerance in each matrix, for the same uptrend fixture and seed. All native paths replayed exactly on AC. [AC matrix receipt](runtime/benchmarks/MATRIX-4090-AC.json) · [Earlier mixed-power receipt](runtime/benchmarks/MATRIX-4090.json)

This is a source package for independent review. The measured timing is not a general performance claim across GPUs, models or inputs. Runtime and numerical agreement do not establish forecast accuracy or calibration.

## Included

- [Rust/CUDA inference implementation and setup](runtime/README.md), including an automatic GPU and dependency scanner and a verified checkpoint download helper.
- [A reproducible synthetic benchmark](runtime/README.md#reproduce-the-comparison) against the unmodified PR #393 checkout.
- [A Rust/Polars candle-preparation example](candle-prep-example/README.md) with synthetic inputs.
- [A draft proposal for Kronos maintainers](runtime/UPSTREAM-DRAFT.md).

The package excludes real market data, private archives, credentials, trained weights, internal schedulers, and trading or settlement code. Public model files must be downloaded separately.

A small input example is included to explain the interface. A broader, provider-neutral data-preparation change is better reviewed as a separate contribution, with benchmarks and market-session tests. [Data preparation scope](DATA-PREPARATION.md)
