# Experimental Rust/CUDA inference for full sliding windows

I’d like feedback on a Rust/CUDA inference prototype for the case where the historical context already fills the configured window. It computes the historical prefix once for each shift, shares its attention state across paths, and retains each generated trajectory. It uses the public Kronos checkpoints and tokenizers.

Anpl1623’s append-only cache in PR #393 already addresses the case where the history and forecast fit inside the window. On one periodic Mini input at `497 + 15`, stock took 11.32 s and PR #393 took 8.48 s with 32 cached calls and bit-for-bit matching paths. On the full `512 + 15` input, stock took 11.65 s and PR #393 took 11.69 s with zero cached calls and bit-for-bit matching paths. Rust/CUDA took 0.82 s on that full-window input with all 1,024 paths within tolerance. [PR #393](https://github.com/shiyu-coder/Kronos/pull/393) · [Direct comparison receipt](benchmarks/THREE-WAY-4090-AC.json)

| Checkpoint | PR #393 fallback median | Rust/CUDA median | Paths within tolerance |
| --- | ---: | ---: | ---: |
| Mini | 11.78 s | 0.71 s | 3,072 / 3,072 |
| Small | 59.72 s | 2.05 s | 3,072 / 3,072 |
| Base | 226.05 s | 5.36 s | 3,071 / 3,072 |

The matrix used an RTX 4090 Laptop GPU on verified AC power, with three generated histories and seeds per checkpoint, 15 forecast steps and 1,024 paths per case. Both routes warmed a seed batch before timing. The repository includes the full receipts, fixtures and benchmark commands. [Audit guide](benchmarks/AUDIT.md) · [AC matrix receipt](benchmarks/MATRIX-4090-AC.json)

The Base uptrend case at seed `77119` reproduced a one-path discrepancy at the fixed tolerance of 0.0005 normalized units plus two float32 ULPs. All native trajectories replayed exactly within the backend. This draft seeks feedback on the approach, comparator, and failure case before any merge recommendation.
