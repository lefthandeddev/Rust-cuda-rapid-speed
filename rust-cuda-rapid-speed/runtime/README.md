# Kronos full-window inference

This experimental backend implements Kronos inference for the profile below using Rust, CUDA and native LibTorch. It precomputes one historical prefix for each shifted window and shares attention keys and values across forecast paths. The model weights and tokenizer are the public upstream checkpoints.

## Tested profile and limits

- Windows x64, MSVC, CUDA 13.0 and LibTorch/PyTorch 2.13.0+cu130. Inference comparisons have run on an RTX 3060 Ti and an RTX 4090 Laptop GPU.
- The standalone scanner detected an RTX 4090 Laptop GPU (compute capability 8.9, driver 616.64) and correctly reported incomplete setup in the first session. The broader inference benchmark was later run on that GPU with a working LibTorch and Python reference environment. [Scanner receipt](benchmarks/GPU-SCANNER-4090.json).
- CUDA 13.0 is required; the fused sampler links to `nvrtc64_130_0.dll`. Other CUDA toolkit and LibTorch versions have not been qualified.
- FP32, 512 history candles, 15 forecast candles, temperature 1, top-p 1 and top-k 0.
- Up to 1,024 paths, in seed batches of 32 for mini, 16 for small and 8 for base.
- The initial benchmark covers one Mini history and seed on the RTX 3060 Ti. The 4090 matrix covers nine cases, with one path outside tolerance in the Base uptrend case. Other inputs, GPUs, runtime versions and sampling profiles require their own checks.
- The scanner identifies candidate Turing or newer GPUs (compute capability 7.5+) and reports toolchain prerequisites. Other 30-series models, 50-series cards and all other devices without an end-to-end receipt remain unverified until they run the full comparison. CUDA 13 requires an r580 or newer driver.
- Inference uses a custom CUDA kernel and assumes the default CUDA stream. Concurrent use with other streams or externally managed CUDA contexts has not been qualified.
- The local near-tie guard and tolerance are engineering checks chosen for this evaluation. They are not an upstream Kronos numerical guarantee.

The library has no Python process dependency. The comparative benchmark runs the unchanged Python implementation from [PR #393](https://github.com/shiyu-coder/Kronos/pull/393) as a reference.

## Check your GPU

In PowerShell run `./inspect-gpu.ps1` from this directory. It checks the available NVIDIA GPUs, driver, compute capability, free memory, Rust, CUDA compiler, MSVC tools, and LibTorch files. It finds LibTorch through `LIBTORCH`, an activated virtual environment, or `-LibTorch <path>`. `-Json` produces machine-readable output without local filesystem paths by default. Add `-IncludeLocalPaths` only when you want the local LibTorch path included. The scanner checks prerequisites and does not upload anything.

Set `CUDA_VISIBLE_DEVICES` before starting the program to select a GPU. The scanner lists physical device indices from nvidia-smi. The runtime uses CUDA-visible device 0. A GPU listed as a candidate has not automatically passed full forecast parity.

At model load, the runtime compiles the fused sampler for the detected GPU and compares representative Philox noise, token choices and near-tie flags against the local ATen runtime. If this check fails or NVRTC cannot compile that architecture, the runtime uses ATen sampling. It also selects a conservative dispatch size based on free VRAM after loading and falls back to ordinary matrix-multiplication attention if the efficient backend is unavailable. Lower free memory may still cause an out-of-memory error. `Forecaster::hardware()`, `sampler_status()`, and `dispatch_groups()` report the selected configuration.

The RNG check is a component check, not a guarantee of full-model agreement. Run the included end-to-end benchmark on each device and runtime before relying on results. The sampler validation and the ATen sampling fallback reseed the default CUDA generator; serialize calls with any other work sharing that generator. Set `KRONOS_DISABLE_FUSED=1` to force the ATen fallback for diagnosis.

## Reproduce the comparison

1. Install Rust for MSVC, CUDA 13.0, and a CUDA-enabled PyTorch 2.13.0 runtime. Use the torch package directory containing include and lib for LibTorch. The reference requires einops, huggingface_hub, numpy, pandas, safetensors and tqdm.
2. Download config.json and model.safetensors for [Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini) and [Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) into separate named folders in a cache. Use the public revisions in pins.json. The native loader checks both config and weight hashes. To fetch only the two filesets needed for the mini benchmark, run `./fetch-weights.ps1 -Cache $weights -Models Mini`. Omit `-Models` to fetch all three checkpoints and both tokenizers. The helper uses pinned public HTTPS URLs, verifies each file, and refuses to replace an existing mismatched file.
3. Clone the official repository and check out the pinned PR revision.

       git clone https://github.com/shiyu-coder/Kronos.git reference
       git -C reference fetch origin pull/393/head
       git -C reference checkout --detach 6189b25227ea700edd90f303ffa97235d9d6c86c

4. Run the scanner, then run the benchmark with local paths for the named parameters. The benchmark also runs the scanner automatically.

       ./inspect-gpu.ps1 -LibTorch $torchDirectory

       ./run-benchmark.ps1 -Python $python -LibTorch $torchDirectory -WeightsCache $weights -Reference ./reference -Receipt ./new-receipt.json

The benchmark constructs a synthetic input and compares all paths. It measures one invocation per route while another GPU task was active. It excludes model loading, process startup, and archive writes. Each route uses the same fixture, model, seed batches and sampling settings, but they are measured at different times. Repeat on an otherwise idle machine and report multiple runs before making broader performance claims. The native result was within the locally chosen tolerance of 0.0005 normalized units plus two float32 ULPs per value, and was not bitwise identical to upstream. [Receipt](benchmarks/BENCHMARK.json)

### Run the broader comparison

Fetch all three pinned checkpoints and both tokenizers with `./fetch-weights.ps1 -Cache $weights` and pass `-Matrix` to the benchmark command above. The matrix runs Mini, Small, and Base on three generated 512-candle histories at distinct UTC origins and seeds. Each case compares all 1,024 paths against the pinned PR #393 full-window fallback and checks exact replay across all 1,024 native paths. Both routes warm a seed batch before timing. The receipt retains one reference timing and two native timings per case plus the GPU, sampler choice and error statistics. Each completed case is also printed as a JSON line, so partial results are visible if the test is interrupted.

The fixtures cover a normalized periodic pattern, low-volatility upward drift, and a reversal with higher variability and a change in volume. Each route receives the same history tensor and UTC calendar tensor for each case. A path fails if any of its 90 forecast values exceeds the documented tolerance. The replay check compares every output bit to the first native run.

The first 4090 matrix recorded a switch from battery to AC during the final Base case. The full nine-case rerun reused the same benchmark binary, reference revision, inputs and seeds. Windows reported AC at both endpoints and no logged power-source changes in between. Use the AC receipt for the comparison across models. [AC matrix receipt](benchmarks/MATRIX-4090-AC.json) · [Power verification](benchmarks/MATRIX-4090-AC-POWER.json) · [Earlier mixed-power receipt](benchmarks/MATRIX-4090.json)

Both matrix runs found one out-of-tolerance path in the Base uptrend case at seed `77119`, with the same maximum normalized error of 2.5308. The AC rerun had exact same-seed native replay for all nine cases. The benchmark exited with a failed parity gate.

The one-case Mini check on AC used the original benchmark protocol, which omits the matrix warmup. [One-case 4090 AC receipt](benchmarks/MINI-4090-AC.json)

### Compare directly with stock Kronos

Check out official Kronos revision `67b630e67f6a18c9e9be918d9b4337c960db1e9a` in a separate directory. Use `-StockReference <directory>` in place of `-Matrix` with the benchmark command above. The adapter captures stock Kronos's raw paths before the original averaging step, leaving the averaging step timed. It measures PR #393 on both sides of the cache boundary and compares all 1,024 full-window native paths to stock. It also reports a separate stock run with PyTorch's `high` matmul precision setting. [Comparator guide](benchmarks/AUDIT.md#how-to-choose-a-three-way-comparison)

On a laptop, keep the power source stable and check for standby events before accepting the timing receipt. The direct Mini comparison completed on AC with no standby transitions. [Direct comparison receipt](benchmarks/THREE-WAY-4090-AC.json) · [Power and standby verification](benchmarks/THREE-WAY-4090-AC-POWER.json)

## Use the Rust library

Set LIBTORCH to the torch package directory when building. Add its lib directory to PATH and set KRONOS_LIBTORCH_DLL_DIR to the absolute lib directory before starting the program.

Load one Forecaster with a weights cache and Checkpoint. Provide normalized FP32 history shaped [1, 512, 6] in open, high, low, close, volume, amount order. Provide Int64 UTC calendar stamps shaped [1, 527, 5] in minute, hour, weekday (Monday = 0), day, month order. The output is [paths, 15, 6]. Apply the original normalization scale and mean to recover original units. Reuse the origin seed to reproduce a run.

## Attribution

The project credits the original Kronos authors and retains their MIT license notice. The modified, vendored torch-sys bridge carries its upstream MIT and Apache notices. Other dependencies and runtime components are obtained separately. See [third-party provenance](THIRD_PARTY.md).
