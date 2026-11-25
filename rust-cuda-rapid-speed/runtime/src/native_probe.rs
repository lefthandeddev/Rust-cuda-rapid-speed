use chrono::{DateTime, Datelike, Timelike};
use kronos_full_window::{Checkpoint, Forecaster, HORIZON, Result};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    time::Instant,
};
use tch::{Device, Tensor};

mod matrix;
mod three_way;

const SEED: i64 = 482731;
const PATHS: i64 = 1024;
const BATCH: i64 = 32;
const ORIGIN_MS: i64 = 1_704_067_200_000;

// Fixed, normalized synthetic inputs. Each column combines two periodic
// patterns. Values are exactly representable as f32 and timestamps are UTC.
fn fixture(context: i64) -> (Vec<f32>, Vec<i64>) {
    let history = (512 - context..512)
        .flat_map(|row| {
            (0..6).map(move |col| {
                let trend = (row * (3 + 2 * col) + 29 * col) % (79 + 2 * col);
                let pulse = ((row / (5 + col) % 11) - 5) * (2 + col);
                (trend - 40 + pulse) as f32 / 32.
            })
        })
        .collect();
    let stamps = (-context..HORIZON)
        .flat_map(|step| {
            let t = DateTime::from_timestamp_millis(ORIGIN_MS + step * 60_000).unwrap();
            [
                t.minute() as i64,
                t.hour() as i64,
                t.weekday().num_days_from_monday() as i64,
                t.day() as i64,
                t.month() as i64,
            ]
        })
        .collect();
    (history, stamps)
}

fn reference(
    python: &PathBuf,
    script: &PathBuf,
    checkout: &PathBuf,
    cache: &PathBuf,
    context: i64,
    cached: bool,
) -> Result<(Value, Vec<f32>)> {
    let (values, stamps) = fixture(context);
    Reference {
        python,
        script,
        checkout,
        cache,
    }
    .forecast(context, BATCH, SEED, cached, &[], &values, &stamps)
}

struct Reference<'a> {
    python: &'a PathBuf,
    script: &'a PathBuf,
    checkout: &'a PathBuf,
    cache: &'a PathBuf,
}

impl Reference<'_> {
    fn forecast(
        &self,
        context: i64,
        batch: i64,
        seed: i64,
        cached: bool,
        sampler_options: &[&str],
        values: &[f32],
        stamps: &[i64],
    ) -> Result<(Value, Vec<f32>)> {
        let mut command = Command::new(self.python);
        command
            .arg("-B")
            .arg(self.script)
            .arg(self.checkout)
            .arg(self.cache)
            .args([
                context.to_string(),
                HORIZON.to_string(),
                PATHS.to_string(),
                batch.to_string(),
                seed.to_string(),
                (cached as u8).to_string(),
            ]);
        command.args(sampler_options);
        let mut proc = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        {
            let mut pipe = proc.stdin.take().ok_or("missing reference stdin")?;
            for value in values {
                pipe.write_all(&value.to_le_bytes())?;
            }
            for stamp in stamps {
                pipe.write_all(&stamp.to_le_bytes())?;
            }
        }
        let reply = proc.wait_with_output()?;
        if !reply.status.success() {
            return Err(format!("upstream reference exited with {}", reply.status).into());
        }
        let newline = reply
            .stdout
            .iter()
            .position(|b| *b == b'\n')
            .ok_or("missing timing receipt")?;
        let receipt = serde_json::from_slice(&reply.stdout[..newline])?;
        let data = &reply.stdout[newline + 1..];
        if data.len() != (PATHS * HORIZON * 6 * 4) as usize {
            return Err("wrong reference forecast size".into());
        }
        let output = data
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        Ok((receipt, output))
    }
}

fn parity(expected: &[f32], actual: &[f32]) -> Result<Value> {
    if expected.len() != actual.len() || expected.is_empty() || expected.len() % 90 != 0 {
        return Err("incompatible output shapes".into());
    }
    let mut max_diff = 0f32;
    let mut outside = 0;
    for (a, b) in expected.chunks_exact(90).zip(actual.chunks_exact(90)) {
        let mut bad = false;
        for (&x, &y) in a.iter().zip(b) {
            if !x.is_finite() || !y.is_finite() {
                return Err("nonfinite forecast".into());
            }
            let spacing = f32::from_bits(x.abs().to_bits() + 1) - x.abs();
            let diff = (x - y).abs();
            max_diff = max_diff.max(diff);
            bad |= diff > 0.0005 + 2. * spacing;
        }
        outside += usize::from(bad);
    }
    Ok(
        json!({"paths":expected.len()/90,"outside_tolerance":outside,"max_abs_difference":max_diff,
              "bit_exact":expected.iter().zip(actual).all(|(a,b)| a.to_bits() == b.to_bits())}),
    )
}

fn run() -> Result<()> {
    let mut args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let stock = if args.len() == 7 && args[5].as_os_str() == "--stock-reference" {
        let checkout = args.pop().unwrap();
        args.pop();
        Some(checkout)
    } else {
        None
    };
    let matrix = args.last().is_some_and(|arg| arg.as_os_str() == "--matrix");
    if matrix {
        args.pop();
    }
    let [python, script, checkout, cache, receipt] = args.as_slice() else {
        return Err("usage: kronos-full-window-bench <python> <reference_probe.py> <PR checkout> <weights cache> <output receipt> [--matrix | --stock-reference <checkout>]".into());
    };
    let revision = Command::new("git")
        .arg("-C")
        .arg(checkout)
        .args(["rev-parse", "HEAD"])
        .output()?;
    if !revision.status.success() {
        return Err("could not resolve PR revision".into());
    }
    let revision = String::from_utf8(revision.stdout)?.trim().to_owned();
    if revision != "6189b25227ea700edd90f303ffa97235d9d6c86c" {
        return Err("unexpected PR #393 reference revision".into());
    }
    let dirty = Command::new("git")
        .arg("-C")
        .arg(checkout)
        .args(["diff", "--quiet", "HEAD", "--", "model"])
        .status()?;
    if !dirty.success() {
        return Err("reference model files differ from the pinned checkout".into());
    }
    let comparator = Reference {
        python,
        script,
        checkout,
        cache,
    };
    if let Some(stock_checkout) = stock {
        return three_way::run(&comparator, &stock_checkout, receipt, &revision);
    }
    if matrix {
        return matrix::run(&comparator, receipt, &revision);
    }
    let model = Forecaster::load(cache, Checkpoint::Mini)?;
    let (full_reference, reference_values) =
        reference(python, script, checkout, cache, 512, false)?;
    let (full_pr, full_values) = reference(python, script, checkout, cache, 512, true)?;
    let (short_reference, short_values) = reference(python, script, checkout, cache, 497, false)?;
    let (short_pr, cached_short_values) = reference(python, script, checkout, cache, 497, true)?;

    let (values, stamps) = fixture(512);
    let input = Tensor::from_slice(&values).view([1, 512, 6]);
    let stamps = Tensor::from_slice(&stamps).view([1, 527, 5]);
    tch::Cuda::synchronize(0);
    let started = Instant::now();
    let generated = model.forecast(&input, &stamps, SEED, PATHS)?;
    let fallbacks = generated.fallback_rows;
    let native = generated.paths.to_device(Device::Cpu).contiguous();
    let seconds = started.elapsed().as_secs_f64();
    let replay = model
        .forecast(&input, &stamps, SEED, PATHS)?
        .paths
        .to_device(Device::Cpu)
        .contiguous();
    let replay_exact = native.equal(&replay);
    let native_values: Vec<f32> = Vec::try_from(native.view([-1]))?;
    let qualification = parity(&reference_values, &native_values)?;
    let summary = json!({
        "model":"Kronos-mini","fixture":"deterministic normalized synthetic candles",
        "hardware":{"name": model.hardware().name, "compute_major":model.hardware().compute_major,
            "compute_minor":model.hardware().compute_minor, "free_bytes":model.hardware().free_bytes,
            "total_bytes":model.hardware().total_bytes},
        "sampler_status":model.sampler_status(),"dispatch_groups":model.dispatch_groups(),
        "comparison_commit":revision,"seed":SEED,"paths":PATHS,"legacy_seed_batch":BATCH,"horizon":HORIZON,
        "temperature":1,"top_p":1,"top_k":0,
        "full_window":{"reference":full_reference,"pr393":full_pr,"pr393_parity":parity(&reference_values,&full_values)?,
            "rust_cuda":{"elapsed_s":seconds,"replay_exact":replay_exact,"fallback_rows":fallbacks,"parity":qualification}},
        "append_only_window":{"reference":short_reference,"pr393":short_pr,"pr393_parity":parity(&short_values,&cached_short_values)?}
    });
    let mut output = fs::File::options()
        .write(true)
        .create_new(true)
        .open(receipt)?;
    serde_json::to_writer_pretty(&mut output, &summary)?;
    output.sync_all()?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if qualification["outside_tolerance"] != 0 || !replay_exact {
        return Err("native qualification failed on the synthetic fixture".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    run()
}
