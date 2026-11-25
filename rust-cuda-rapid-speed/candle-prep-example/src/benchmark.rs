use super::{CONTEXT, MINUTE_MS, ORIGIN_MS, Result, normalize, synthetic_candles};
use polars::prelude::*;
use serde_json::{Value, json};
use std::{fs::File, hint::black_box, path::Path, time::Instant};

const SOURCE_ROWS: i64 = 16_384;
const HORIZON: i64 = 15;
const ORIGINS: i64 = 512;
const HOLDOUT_ROW: i64 = 8_192;

fn window(
    source: &DataFrame,
    row: i64,
    indexed: bool,
    training: bool,
) -> Result<(DataFrame, Value, Vec<f32>)> {
    let origin = ORIGIN_MS + row * MINUTE_MS;
    let subset = indexed.then(|| source.slice(row - CONTEXT as i64, CONTEXT));
    let (context, mut receipt) = normalize(subset.as_ref().unwrap_or(source), origin)?;
    receipt["source_rows"] = json!(source.height());
    let targets = if training {
        let last = row + HORIZON - 1;
        if last >= HOLDOUT_ROW {
            return Err("training target crosses the holdout boundary".into());
        }
        let fields = receipt["fields"]["close"]
            .as_object()
            .ok_or("missing close scale")?;
        let mean = fields["mean"].as_f64().ok_or("missing close mean")? as f32;
        let scale = fields["scale"].as_f64().ok_or("missing close scale")? as f32;
        source
            .column("close")?
            .f32()?
            .slice(row, HORIZON as usize)
            .into_no_null_iter()
            .map(|close| (close - mean) / scale)
            .collect()
    } else {
        Vec::new()
    };
    Ok((context, receipt, targets))
}

fn offsets() -> impl Iterator<Item = i64> {
    (0..ORIGINS).map(|index| CONTEXT as i64 + index * HORIZON)
}

fn bench(source: &DataFrame, indexed: bool, training: bool) -> Result<f64> {
    let start = Instant::now();
    for row in offsets() {
        black_box(window(source, row, indexed, training)?);
    }
    Ok(start.elapsed().as_secs_f64())
}

pub(super) fn run(receipt: &Path) -> Result<()> {
    let source = synthetic_candles(0..SOURCE_ROWS)?;
    let mut results = Vec::new();
    for training in [false, true] {
        for row in offsets() {
            let (slow, slow_scale, slow_targets) = window(&source, row, false, training)?;
            let (fast, fast_scale, fast_targets) = window(&source, row, true, training)?;
            if slow.shape() != fast.shape()
                || slow
                    .get_columns()
                    .iter()
                    .zip(fast.get_columns())
                    .any(|(a, b)| !a.equals_missing(b))
                || slow_scale != fast_scale
                || slow_targets != fast_targets
                || (training && fast_targets.len() != HORIZON as usize)
            {
                return Err("preparation output mismatch".into());
            }
        }
        if training && window(&source, HOLDOUT_ROW - HORIZON + 1, true, true).is_ok() {
            return Err("training preparation accepted a target in the holdout interval".into());
        }
        let mut scan = Vec::new();
        let mut index = Vec::new();
        // Alternate run order to reduce systematic warm-cache bias.
        for trial in 0..5 {
            if trial % 2 == 0 {
                scan.push(bench(&source, false, training)?);
                index.push(bench(&source, true, training)?);
            } else {
                index.push(bench(&source, true, training)?);
                scan.push(bench(&source, false, training)?);
            }
        }
        results.push(json!({
            "mode": if training { "training-window-preparation" } else { "inference-window-preparation" },
            "full_scan_s": scan, "indexed_slice_s": index,
            "exact_matched_windows": ORIGINS,
            "labels_per_origin": if training { HORIZON } else { 0 },
            "holdout_boundary_checked": training
        }));
    }
    let mut file = File::options().write(true).create_new(true).open(receipt)?;
    serde_json::to_writer_pretty(
        &mut file,
        &json!({
            "fixture": "generated contiguous one-minute candles", "source_rows": SOURCE_ROWS, "history_rows": CONTEXT,
            "origins_per_trial": ORIGINS, "trials": 5, "holdout_starts_at_row": HOLDOUT_ROW,
            "scope": "in-memory preparation only; excludes Parquet I/O, tokenizer, and model training",
            "baseline": "whole-frame scan per origin with the same validation and scaling as the indexed route",
            "results": results
        }),
    )?;
    file.sync_all()?;
    Ok(())
}
