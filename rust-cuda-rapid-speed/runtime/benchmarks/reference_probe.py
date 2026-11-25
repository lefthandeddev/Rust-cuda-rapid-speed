"""Run a pinned Kronos sampler and capture its individual paths."""

import contextlib
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings


def main():
    root, cache, context, horizon, paths, batch, seed, requested, *options = sys.argv[1:]
    checkpoint = options[0] if options else "Kronos-mini"
    route = options[1] if len(options) > 1 else "pr393"
    if route not in ("pr393", "stock", "stock-tf32") or (route != "pr393" and requested != "0"):
        raise ValueError("unexpected reference route")
    tokenizers = {
        "Kronos-mini": "Kronos-Tokenizer-2k",
        "Kronos-small": "Kronos-Tokenizer-base",
        "Kronos-base": "Kronos-Tokenizer-base",
    }
    context, horizon, paths, batch, seed, requested = map(
        int, (context, horizon, paths, batch, seed, requested)
    )
    payload = bytearray(sys.stdin.buffer.read())
    sys.path.insert(0, str(Path(root).resolve()))
    import torch
    import model.kronos as kronos

    with contextlib.redirect_stdout(sys.stderr):
        model = kronos.Kronos.from_pretrained(Path(cache) / checkpoint, local_files_only=True).cuda().eval()
        tokenizer = kronos.KronosTokenizer.from_pretrained(
            Path(cache) / tokenizers[checkpoint], local_files_only=True
        ).cuda().eval()

    end = context * 6 * 4
    values = torch.frombuffer(payload, dtype=torch.float32, count=context * 6).view(1, context, 6).cuda()
    stamps = torch.frombuffer(payload, dtype=torch.int64, offset=end).view(1, context + horizon, 5).cuda().float()
    pieces = []
    cached_calls = 0
    captured = []

    def count_cached(*args, **kwargs):
        nonlocal cached_calls
        cached_calls += 1
        return cached_path(*args, **kwargs)

    class CaptureMean:
        """Keep the stock sampler and reduction, observing its pre-mean array."""
        def __init__(self, numpy):
            self.numpy = numpy

        def __getattr__(self, name):
            return getattr(self.numpy, name)

        def mean(self, values, *args, **kwargs):
            if values.ndim == 4 and kwargs.get("axis") == 1:
                captured.append(values)
            return self.numpy.mean(values, *args, **kwargs)

    if route == "pr393":
        cached_path = kronos.cached_auto_regressive_inference
        kronos.cached_auto_regressive_inference = count_cached
    else:
        kronos.np = CaptureMean(kronos.np)
        torch.set_float32_matmul_precision("high" if route == "stock-tf32" else "highest")

    def forecast(sample_count, seed):
        torch.manual_seed(seed)
        args = (tokenizer, model, values, stamps[:, :context], stamps[:, context:], 512, horizon)
        sampling = dict(T=1.0, top_k=0, top_p=1.0, sample_count=sample_count)
        if route == "pr393":
            return kronos.auto_regressive_inference(*args, **sampling, return_paths=True,
                                                   use_cache=bool(requested))
        kronos.auto_regressive_inference(*args, **sampling)
        if len(captured) != 1:
            raise RuntimeError("stock sampler did not expose one pre-mean array")
        return captured.pop()

    if options:
        # Warm one full seed batch outside the timing, as the native route
        # does. Keep the original smoke benchmark's methodology intact.
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast(batch, seed)
        cached_calls = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode(), warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("once")
        for group in range(paths // batch):
            output = forecast(batch, seed + group)
            pieces.append(torch.as_tensor(output[0, :, -horizon:, :]))
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    output = torch.cat(pieces).contiguous()
    info = {"context": context, "cache_requested": bool(requested),
            "cached_calls": cached_calls, "elapsed_s": elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "fallback_warning": any("falling back" in str(note.message) for note in notices),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "route": route, "float32_matmul_precision": torch.get_float32_matmul_precision()}
    sys.stdout.buffer.write((json.dumps(info) + "\n").encode())
    sys.stdout.buffer.write(ctypes.string_at(output.data_ptr(), output.numel() * 4))


if __name__ == "__main__":
    main()
