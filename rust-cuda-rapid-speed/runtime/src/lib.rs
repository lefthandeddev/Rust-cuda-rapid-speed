#![doc = "Experimental FP32 Kronos inference for the qualified 512/15 profile."]
#[cfg(not(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc")))]
compile_error!("The qualified native runtime currently requires Windows x64 with MSVC.");

mod cuda_dll;
#[path = "tch_adapter.rs"]
mod cuda_draw;
mod model;
mod split_attention;

use std::path::Path;
use tch::{Kind, Tensor};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const CONTEXT: i64 = model::CONTEXT;
pub const HORIZON: i64 = model::HORIZON;
const MAX_PATHS: i64 = 1024;
const DISPATCH_GROUPS: i64 = 32;
pub use cuda_dll::GpuInfo;

#[derive(Clone, Copy, Debug)]
pub enum Checkpoint {
    Mini,
    Small,
    Base,
}

impl Checkpoint {
    fn name_and_batch(self) -> (&'static str, i64) {
        match self {
            Self::Mini => ("Kronos-mini", 32),
            Self::Small => ("Kronos-small", 16),
            Self::Base => ("Kronos-base", 8),
        }
    }
}

/// One pinned model and tokenizer, reusable across independent forecast origins.
pub struct Forecaster {
    model: model::Model,
    draw: Option<cuda_draw::CudaDraw>,
    seed_batch: i64,
    hardware: GpuInfo,
    dispatch_groups: i64,
    sampler_status: String,
}

pub struct Forecast {
    /// Normalized [path, horizon, OHLCV+amount] on CUDA device 0.
    pub paths: Tensor,
    pub fallback_rows: usize,
}

impl Forecaster {
    /// Loads and verifies the public checkpoint and its tokenizer from a local cache.
    pub fn load(cache: &Path, checkpoint: Checkpoint) -> Result<Self> {
        cuda_dll::register_cuda()?;
        if !tch::Cuda::is_available() {
            return Err("CUDA device 0 is unavailable".into());
        }
        let _no_grad = tch::no_grad_guard();
        // Initialize device 0 in the CUDA-visible device list before querying
        // its current driver context. CUDA_VISIBLE_DEVICES controls selection.
        let _activation = Tensor::empty([1], (Kind::Float, model::DEVICE));
        let before_model = cuda_dll::current_gpu()?;
        if before_model.free_bytes < 512 * 1024 * 1024 {
            return Err(
                "less than 512 MiB of free GPU memory before loading; close other GPU workloads"
                    .into(),
            );
        }
        let (name, seed_batch) = checkpoint.name_and_batch();
        let pins = serde_json::from_str(include_str!("../pins.json"))?;
        let model = model::Model::load(cache, &pins, name)?;
        let hardware = cuda_dll::current_gpu()?;
        let gib = 1024usize * 1024 * 1024;
        let dispatch_groups = if hardware.free_bytes >= 3 * gib {
            DISPATCH_GROUPS
        } else if hardware.free_bytes >= 2 * gib {
            8
        } else {
            2
        };
        let (draw, sampler_status) = if std::env::var_os("KRONOS_DISABLE_FUSED").is_some() {
            (
                None,
                "ATen sampling fallback: fused sampler disabled".to_string(),
            )
        } else {
            match cuda_draw::CudaDraw::load() {
                Ok(draw) => match draw.validate_against_aten() {
                    Ok(true) => (
                        Some(draw),
                        "fused sampler passed local ATen RNG and draw checks".to_string(),
                    ),
                    Ok(false) => (
                        None,
                        "ATen sampling fallback: fused sampler did not match local RNG".to_string(),
                    ),
                    Err(error) => (
                        None,
                        format!("ATen sampling fallback: sampler check failed: {error}"),
                    ),
                },
                Err(error) => (
                    None,
                    format!("ATen sampling fallback: native kernel unavailable: {error}"),
                ),
            }
        };
        Ok(Self {
            model,
            draw,
            seed_batch,
            hardware,
            dispatch_groups,
            sampler_status,
        })
    }

    /// The selected CUDA-visible GPU and the memory observed after model load.
    pub fn hardware(&self) -> &GpuInfo {
        &self.hardware
    }

    /// Records whether the fused RNG passed the local device's ATen checks.
    pub fn sampler_status(&self) -> &str {
        &self.sampler_status
    }

    /// Conservative number of seed batches grouped in each dispatch.
    pub fn dispatch_groups(&self) -> i64 {
        self.dispatch_groups
    }

    /// Draws with temperature 1, top-p 1 and top-k disabled.
    ///
    /// History is Float32 [1, 512, 6] with normalized OHLCV and amount.
    /// UTC stamps are Int64 [1, 527, 5] in minute, hour, weekday (Monday = 0),
    /// day, month order. The 15 future stamps immediately follow the history.
    pub fn forecast(
        &self,
        history: &Tensor,
        stamps: &Tensor,
        origin_seed: i64,
        paths: i64,
    ) -> Result<Forecast> {
        if history.kind() != Kind::Float
            || history.size() != [1, CONTEXT, 6]
            || stamps.kind() != Kind::Int64
            || stamps.size() != [1, CONTEXT + HORIZON, 5]
        {
            return Err("expected FP32 history [1, 512, 6] and Int64 stamps [1, 527, 5]".into());
        }
        if !(1..=MAX_PATHS).contains(&paths) || paths % self.seed_batch != 0 {
            return Err(format!(
                "choose a positive multiple of {} paths up to {MAX_PATHS}",
                self.seed_batch
            )
            .into());
        }
        if !(0..=i64::MAX - MAX_PATHS).contains(&origin_seed) {
            return Err("origin seed is outside the supported range".into());
        }
        if history.isfinite().all().int64_value(&[]) != 1 {
            return Err("history must be finite".into());
        }
        let maximum = [59, 23, 6, 31, 12];
        let minimum = [0, 0, 0, 1, 1];
        for (index, (min, max)) in minimum.into_iter().zip(maximum).enumerate() {
            let values = stamps.select(-1, index as i64);
            if values.min().int64_value(&[]) < min || values.max().int64_value(&[]) > max {
                return Err(format!(
                    "timestamp component {index} is outside its UTC calendar range"
                )
                .into());
            }
        }
        let _no_grad = tch::no_grad_guard();
        let input = history.to_device(model::DEVICE);
        let prepared = self.model.prepare(&input, stamps.to_device(model::DEVICE));
        let options = model::DrawOptions {
            fused: self.draw.as_ref(),
            selective_fallback: true,
            split_attention: true,
        };
        let (paths, fallback_rows) = prepared.draw(
            origin_seed,
            self.seed_batch,
            self.dispatch_groups,
            paths,
            options,
        );
        Ok(Forecast {
            paths,
            fallback_rows,
        })
    }
}
