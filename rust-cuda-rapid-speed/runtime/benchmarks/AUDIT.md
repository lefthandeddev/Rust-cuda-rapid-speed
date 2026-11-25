# Benchmark audit guide

## Which route ran

The reference adapter runs PR #393 at pinned revision `6189b25227ea700edd90f303ffa97235d9d6c86c`. The PR uses append-only key/value caching when the history and forecast fit inside the configured context limit. It selects its uncached sliding-window route when generating the forecast would require dropping old context. This project tests a **configured limit of 512 candles**, including for Mini. The pinned comparator and its fallback rule are public. [PR #393](https://github.com/shiyu-coder/Kronos/pull/393) · [Pinned source](https://github.com/shiyu-coder/Kronos/blob/6189b25227ea700edd90f303ffa97235d9d6c86c/model/kronos.py#L398-L424)

The one-case Mini check on the RTX 4090 Laptop GPU used the periodic fixture and the same seed for both reference modes. It confirms when the cache runs. The Rust/CUDA timing in this check uses the one-case protocol and is separate from the warmed matrix.

| History + forecast | Reference with cache off | PR #393 with cache requested | Cache calls | Rust/CUDA |
| --- | ---: | ---: | ---: | ---: |
| 497 + 15 | 12.22 s | 9.77 s | 32 | — |
| 512 + 15 | 12.91 s | 12.41 s | 0 | 1.57 s |

In this check, PR #393 matched the cache-off reference bit for bit in both rows. The first row measures PR #393’s cache benefit. The second row measures its fallback, the route used as the baseline for the warmed full-window matrix. [One-case 4090 receipt](MINI-4090-AC.json) · [One-case 3060 Ti receipt](BENCHMARK.json)

## Timing and parity

- Each of Mini, Small and Base ran the periodic, uptrend and volatile-reversal fixtures, with seeds `482731`, `77119` and `912457`, respectively. The source defines the histories and UTC timestamps. Each case used 512 history candles, 15 forecast steps and 1,024 individually retained paths at temperature 1, top-p 1 and top-k 0. [Fixture and matrix source](../src/matrix.rs)
- The warmed comparison timed one reference run and two Rust/CUDA runs per case. Both routes warmed a seed batch. Timing excluded process startup, model loading and archive writes. For each model, the chart reports the median of the three reference times and the median of the three case-level native medians. Windows recorded AC at both endpoints with no power-source events during the run. [Stable-AC matrix](MATRIX-4090-AC.json) · [Power verification](MATRIX-4090-AC-POWER.json)
- Each path contains 15 forecast steps and six values per step. A path fails if any value exceeds 0.0005 normalized units plus two float32 ULPs. The native replay check compares all output bits within the same runtime. Reference agreement uses the stated tolerance. [Comparison code](../src/native_probe.rs)
- Mini and Small passed all 3,072 paths per model. Base passed 3,071 of 3,072. The Base uptrend case at seed `77119` had one path outside tolerance, with a maximum normalized difference of 2.5308. The same case failed in the earlier mixed-power run. Native replay was exact across all nine AC cases. [Stable-AC matrix](MATRIX-4090-AC.json) · [Earlier mixed-power matrix](MATRIX-4090.json)

The 42.2× Base figure is a measured runtime ratio for those three synthetic full-window cases, alongside an unresolved parity failure. These fixtures measure runtime and numerical agreement. Forecast accuracy, calibration, training time, and performance on other GPUs or forecast profiles require their own tests.

## Direct comparison with stock Kronos

The standalone comparison pins official Kronos at `67b630e67f6a18c9e9be918d9b4337c960db1e9a`. Its adapter observes the pre-mean array and keeps the stock averaging step in place. All routes used the same periodic Mini fixture, legacy seed batches and timing boundaries. Windows recorded continuous AC power with no standby events. [Direct receipt](THREE-WAY-4090-AC.json) · [Power and standby verification](THREE-WAY-4090-AC-POWER.json)

| Window | Stock Kronos | PR #393 | Rust/CUDA | Stock with PyTorch `high` |
| --- | ---: | ---: | ---: | ---: |
| 497 + 15 | 11.32 s | 8.48 s, active cache | Outside runtime profile | — |
| 512 + 15 | 11.65 s | 11.69 s, uncached fallback | 0.82 s | 8.25 s |

PR #393 matched stock bit for bit in both rows. Rust/CUDA matched all 1,024 full-window paths within tolerance and replayed exactly. With PyTorch's `high` setting, all 1,024 paths exceeded the seeded tolerance on this case. Keep the `high` result as a separate precision experiment. The direct comparison covers one input and one checkpoint. Base and Small runtime figures come from the separate matrix against PR #393's fallback.

## Reproduce

Run the benchmark in the documented Windows/CUDA environment with the pinned public checkpoints. The default run exercises both sides of the cache boundary on Mini. The `-Matrix` mode exercises the full-window route across all three checkpoints and writes the complete receipt even when the parity gate fails. [Setup and commands](../README.md#reproduce-the-comparison)

## How to choose a three-way comparison

| Role | What to run | What to record |
| --- | --- | --- |
| Stock baseline | Pin the official Kronos revision and use its default inference algorithm. | Commit, exact checkpoints, workload, runtime, and raw paths for parity. |
| Optimized alternative | Choose a Kronos-compatible method with the same input and output contract. For PR #393, record which route executed. | Acceleration mode, cache calls, fallbacks, output agreement and timing. |
| Candidate under review | Use the same checkpoints, hardware, inputs, seeds, context, horizon, path count and sampling settings. | The same timing boundaries, peak memory where available, every parity failure and exact replay. |

Treat a fallback as a measured fallback. A route ineligible for the workload stays unranked as an acceleration option. After the first controlled check, repeat cases with the same warmup and rotate run order to reduce thermal and order effects. Report the spread as well as the median when enough repeats exist.

The older one-case receipts report cache-off and cache-requested timings from PR #393's checkout. The `-StockReference` receipt identifies the official stock revision separately. The exploratory `high` matmul result has its own parity report because changing the setting can alter sampled paths. [Stock comparison setup](../README.md#compare-directly-with-stock-kronos) · [PyTorch matmul precision](https://docs.pytorch.org/docs/2.15/generated/torch.set_float32_matmul_precision.html)

PR #192 is another relevant Kronos cache proposal. Its author describes resetting the main-transformer cache on each step once the window overflows. Its reported A100 throughput uses a different context and hardware, so give it a separate row only after a matched run. The `kronos-finance` distribution is useful as a packaging and workflow comparison. Its published description credits stock Kronos for the model code, so benchmarking it as a separate inference engine would require evidence of a different execution path. ONNX Runtime is another candidate if a pinned export can run the same autoregressive sampling and retain individual seeded paths. [PR #192](https://github.com/shiyu-coder/Kronos/pull/192) · [kronos-finance package](https://pypi.org/project/kronos-finance/) · [Kronos ONNX export discussion](https://github.com/shiyu-coder/Kronos/issues/41)

Use the same three roles for data preparation. Compare the stock loader, a compatible optimized loader, and the candidate on the same data with the same outputs and timing boundaries. For training preparation, also match timestamp features, normalization, clipping, the split boundary and shifted targets. The current candle-preparation example compares a full scan and an indexed slice under one synthetic contract. A third loader and a match to upstream training inputs remain separate validation work. [Preparation scope](../../DATA-PREPARATION.md)
