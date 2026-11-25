use super::{BATCH, Reference, SEED, fixture, matrix, parity};
use kronos_full_window::{Checkpoint, Forecaster, Result};
use serde_json::json;
use std::{fs, path::PathBuf, process::Command};
use tch::Tensor;

const STOCK_REVISION: &str = "67b630e67f6a18c9e9be918d9b4337c960db1e9a";

pub(super) fn run(
    pr: &Reference<'_>,
    stock_checkout: &PathBuf,
    output: &PathBuf,
    pr_revision: &str,
) -> Result<()> {
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(stock_checkout)
            .args(args)
            .output()
    };
    let head = git(&["rev-parse", "HEAD"])?;
    if !head.status.success()
        || String::from_utf8(head.stdout)?.trim() != STOCK_REVISION
        || !git(&["diff", "--quiet", "HEAD", "--", "model"])?
            .status
            .success()
    {
        return Err("stock comparison requires the pinned, unmodified upstream model files".into());
    }
    let mut receipt = fs::File::options()
        .write(true)
        .create_new(true)
        .open(output)?;
    let stock = Reference {
        checkout: stock_checkout,
        ..*pr
    };
    let model = Forecaster::load(pr.cache, Checkpoint::Mini)?;
    let checkpoint = "Kronos-mini";
    let (short, short_stamps) = fixture(497);
    eprintln!("Mini, 497 + 15: stock and PR #393 with active cache");
    let (short_stock, short_expected) = stock.forecast(
        497,
        BATCH,
        SEED,
        false,
        &[checkpoint, "stock"],
        &short,
        &short_stamps,
    )?;
    let (short_pr, short_actual) =
        pr.forecast(497, BATCH, SEED, true, &[checkpoint], &short, &short_stamps)?;
    let short_parity = parity(&short_expected, &short_actual)?;
    println!(
        "{}",
        json!({"window": "append-only", "stock": short_stock,
               "pr393_cache": short_pr, "pr393_vs_stock": short_parity})
    );

    let (history, stamps) = fixture(512);
    eprintln!("Mini, 512 + 15: stock, PR #393 fallback, stock with high matmul precision");
    let (full_stock, expected) = stock.forecast(
        512,
        BATCH,
        SEED,
        false,
        &[checkpoint, "stock"],
        &history,
        &stamps,
    )?;
    let (full_pr, pr_paths) =
        pr.forecast(512, BATCH, SEED, true, &[checkpoint], &history, &stamps)?;
    let pr_parity = parity(&expected, &pr_paths)?;
    println!(
        "{}",
        json!({"window": "full sliding", "stock": full_stock,
               "pr393_fallback": full_pr, "pr393_vs_stock": pr_parity})
    );
    let (tf32, tf32_paths) = stock.forecast(
        512,
        BATCH,
        SEED,
        false,
        &[checkpoint, "stock-tf32"],
        &history,
        &stamps,
    )?;
    let tf32_parity = parity(&expected, &tf32_paths)?;

    let history = Tensor::from_slice(&history).view([1, 512, 6]);
    let stamps = Tensor::from_slice(&stamps).view([1, 527, 5]);
    drop(model.forecast(&history, &stamps, SEED, BATCH)?);
    let (native_paths, first_s, _) = matrix::native(&model, &history, &stamps, SEED)?;
    let (replay, second_s, _) = matrix::native(&model, &history, &stamps, SEED)?;
    let native_parity = parity(&expected, &native_paths)?;
    let replay_exact = parity(&native_paths, &replay)?["bit_exact"] == true;
    let expected_routes = short_pr["cached_calls"] == 32
        && full_pr["cached_calls"] == 0
        && full_pr["fallback_warning"] == true;
    let passed = expected_routes
        && [&short_parity, &pr_parity, &native_parity]
            .iter()
            .all(|result| result["outside_tolerance"] == 0)
        && replay_exact;
    serde_json::to_writer_pretty(
        &mut receipt,
        &json!({
            "stock_revision": STOCK_REVISION, "pr393_revision": pr_revision, "model": checkpoint,
            "gpu": model.hardware().name, "sampler_status": model.sampler_status(), "seed": SEED,
            "paths": 1024, "legacy_seed_batch": BATCH, "forecast_steps": 15, "context_limit": 512,
            "sampling": {"temperature": 1, "top_p": 1, "top_k": 0},
            "timing": "One warmed run per Python route and two warmed native runs. Stock keeps its original mean and also captures the pre-mean paths.",
            "append_only": {"stock": short_stock, "pr393_cache": short_pr, "pr393_vs_stock": short_parity},
            "full_window": {"stock": full_stock, "pr393_fallback": full_pr, "pr393_vs_stock": pr_parity,
                "stock_high_matmul": tf32, "stock_high_matmul_vs_stock": tf32_parity,
                "rust_cuda_elapsed_s": [first_s, second_s], "rust_cuda_vs_stock": native_parity,
                "native_same_seed_exact": replay_exact},
            "passed": passed
        }),
    )?;
    receipt.sync_all()?;
    if !passed {
        return Err("the stock/PR/native comparison gate failed; see the receipt".into());
    }
    Ok(())
}
