use super::{HORIZON, PATHS, Reference, SEED, fixture, parity};
use chrono::{DateTime, Datelike, Timelike};
use kronos_full_window::{Checkpoint, Forecaster, Result};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Instant};
use tch::{Device, Tensor};

const MODELS: [(Checkpoint, &str, i64); 3] = [
    (Checkpoint::Mini, "Kronos-mini", 32),
    (Checkpoint::Small, "Kronos-small", 16),
    (Checkpoint::Base, "Kronos-base", 8),
];
const CASES: [(&str, i64); 3] = [
    ("periodic", SEED),
    ("uptrend", 77119),
    ("volatile-reversal", 912457),
];

fn history(case: &str) -> (Vec<f32>, Vec<i64>) {
    if case == "periodic" {
        return fixture(512);
    }
    let trending = case == "uptrend";
    let origin = if trending {
        1_710_259_200_000
    } else {
        1_728_039_600_000
    };
    let mut candles: Vec<[f32; 6]> = Vec::with_capacity(512);
    let mut open = 100.0;
    for row in 0i32..512 {
        let jitter = ((row * 29 % 37) - 18) as f32 / 128.0;
        let drift = if trending {
            0.03
        } else if row < 272 {
            -0.012
        } else {
            0.027
        };
        let close = open + drift + jitter * if trending { 0.5 } else { 2.0 };
        let spread = (1 + row * 7 % 13) as f32 / 64.0;
        let volume =
            (280 + row * 41 % 211) as f32 + if !trending && row >= 272 { 150.0 } else { 0.0 };
        candles.push([
            open,
            close.max(open) + spread,
            close.min(open) - spread,
            close,
            volume,
            volume * close,
        ]);
        open = close;
    }
    for field in 0..6 {
        let mean = candles.iter().map(|row| row[field]).sum::<f32>() / 512.0;
        let variance = candles
            .iter()
            .map(|row| (row[field] - mean).powi(2))
            .sum::<f32>()
            / 512.0;
        let scale = variance.sqrt() + 1e-5;
        for row in &mut candles {
            row[field] = (row[field] - mean) / scale;
        }
    }
    let stamps = (-512..HORIZON)
        .flat_map(|step| {
            let time = DateTime::from_timestamp_millis(origin + step * 60_000).unwrap();
            [
                i64::from(time.minute()),
                i64::from(time.hour()),
                i64::from(time.weekday().num_days_from_monday()),
                i64::from(time.day()),
                i64::from(time.month()),
            ]
        })
        .collect();
    (candles.into_iter().flatten().collect(), stamps)
}

pub(super) fn native(
    model: &Forecaster,
    values: &Tensor,
    stamps: &Tensor,
    seed: i64,
) -> Result<(Vec<f32>, f64, usize)> {
    tch::Cuda::synchronize(0);
    let start = Instant::now();
    let forecast = model.forecast(values, stamps, seed, PATHS)?;
    let output = forecast.paths.to_device(Device::Cpu).contiguous();
    tch::Cuda::synchronize(0);
    let elapsed = start.elapsed().as_secs_f64();
    Ok((
        Vec::try_from(output.view([-1]))?,
        elapsed,
        forecast.fallback_rows,
    ))
}

pub(super) fn run(reference: &Reference<'_>, receipt: &Path, revision: &str) -> Result<()> {
    let mut output = fs::File::options()
        .create_new(true)
        .write(true)
        .open(receipt)?;
    let mut cases = Vec::new();
    let mut passed = true;
    for (checkpoint, model_name, batch) in MODELS {
        let model = Forecaster::load(reference.cache, checkpoint)?;
        let gpu = model.hardware();
        for (fixture_name, seed) in CASES {
            let (history, stamps) = history(fixture_name);
            let values = Tensor::from_slice(&history).view([1, 512, 6]);
            let stamp_tensor = Tensor::from_slice(&stamps).view([1, 527, 5]);
            eprintln!("Starting {model_name} / {fixture_name}");
            let warmup = model.forecast(&values, &stamp_tensor, seed, batch)?;
            drop(warmup);
            tch::Cuda::synchronize(0);
            let (upstream, expected) =
                reference.forecast(512, batch, seed, true, &[model_name], &history, &stamps)?;
            let (actual, first_s, fallback_rows) = native(&model, &values, &stamp_tensor, seed)?;
            let (replay, second_s, _) = native(&model, &values, &stamp_tensor, seed)?;
            let comparison = parity(&expected, &actual)?;
            let replay_exact = parity(&actual, &replay)?["bit_exact"] == true;
            let fallback_confirmed =
                upstream["cached_calls"] == 0 && upstream["fallback_warning"] == true;
            let case_passed =
                comparison["outside_tolerance"] == 0 && replay_exact && fallback_confirmed;
            passed &= case_passed;
            let result = json!({
                "model": model_name, "fixture": fixture_name, "seed": seed, "seed_batch": batch,
                "gpu": gpu.name, "compute_capability": format!("{}.{}", gpu.compute_major, gpu.compute_minor),
                "sampler_status": model.sampler_status(), "dispatch_groups": model.dispatch_groups(),
                "reference": upstream, "reference_fallback_confirmed": fallback_confirmed,
                "native_elapsed_s": [first_s, second_s], "native_fallback_rows": fallback_rows,
                "parity": comparison, "replay_exact_all_paths": replay_exact, "passed": case_passed
            });
            println!("{}", result);
            cases.push(result);
        }
    }
    let binary = fs::read(std::env::current_exe()?)?;
    serde_json::to_writer_pretty(
        &mut output,
        &json!({
            "schema": 1, "comparison_commit": revision, "benchmark_binary_sha256": format!("{:x}", Sha256::digest(binary)),
            "history": 512, "horizon": HORIZON, "paths_per_case": PATHS, "temperature": 1, "top_p": 1, "top_k": 0,
            "tolerance": {"absolute_normalized": 0.0005, "float32_ulps": 2},
            "timing": "One warmed reference call and two warmed native calls per case. Setup and archive writes excluded.",
            "passed": passed, "cases": cases
        }),
    )?;
    output.sync_all()?;
    if !passed {
        return Err("at least one case failed the matrix checks; see the receipt".into());
    }
    Ok(())
}
