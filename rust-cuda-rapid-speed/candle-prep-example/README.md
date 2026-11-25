# Synthetic candle preparation example

This example is independent of the CUDA build. It uses Rust Polars and runs on CPU.

From this directory run:

    cargo test --locked --release
    cargo run --locked --release -- ./example-output

The output directory must be new. Its files are:

- synthetic-candles.parquet with regularly spaced artificial candles and known availability times.
- normalized-context.parquet with the exact 512 completed candles prior to one origin. It keeps open_ms and available_ms alongside the normalized features.
- normalization.json with the timestamp range and the mean and scale for each feature.

Dollar prices and volumes are artificial. For the fixture, amount is generated as close times volume. Supply and identify a measured quote notional or explicitly documented estimate when adapting real data. The example takes UTC millisecond timestamps and float32 OHLCV plus amount. It rejects an incomplete window rather than pulling older data or filling bars.

The core runtime takes a normalized tensor with shape [1, 512, 6] and UTC calendar stamps for the history and 15 forecast periods. Read the six prepared value columns in the order open, high, low, close, volume, amount, and use the timestamp contract in the [runtime guide](../runtime/README.md). The separate inference benchmark uses its own deterministic normalized fixture for matched timings.

The tests cover the exact historical window, a missing minute and a late candle. The CLI reopens the prepared Parquet and compares its schema and each column before writing the [example receipt](EXAMPLE-RECEIPT.json).
## Timing repeated windows

![CPU timing chart comparing whole-frame scans and indexed slices for the inference and training-window examples](../visuals/preparation.svg)

Run `cargo run --release -- --benchmark out.json` to compare a per-origin whole-frame scan with a direct indexed slice on 16,384 generated, contiguous candles. The benchmark times five passes of 512 origins per route and compares the resulting histories and scales before timing.

The example also measures a separate training-data exercise. It appends 15 future close targets normalized with statistics from the history window, checks target equality between preparation routes, and rejects targets that cross a holdout boundary. This exercise compares two routes to the same example contract. It excludes Parquet I/O and does not run or reproduce the upstream Kronos trainer.

| Workload | Whole-frame scan | Indexed slice | Speed ratio |
| --- | ---: | ---: | ---: |
| Inference preparation | 106.16 ms | 73.57 ms | 1.44× |
| Training-window example | 99.70 ms | 78.41 ms | 1.27× |

These are median times for all 512 windows in each of five trials on a Windows desktop with an Intel Core i7-13700K. The routes agreed on every tested history and scale and on all 7,680 targets in the training-window example. [Raw timings](PREP-BENCHMARK.json)
