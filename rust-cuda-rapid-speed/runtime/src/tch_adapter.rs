use std::ptr::null_mut;

use tch::{Device, Kind, Tensor};

#[path = "draw.rs"]
mod draw;

pub use draw::Failure;
use draw::{DrawRequest, GuardedDraw, VOCABULARY};

const GPU: Device = Device::Cuda(0);
const GUARD_MARGIN: f32 = 0.002;

/// Native categorical sampler for the Kronos worker, which runs entirely on
/// device 0's default ATen CUDA stream. Keep it on the model worker thread.
pub struct CudaDraw(GuardedDraw);

pub struct Sampled {
    pub selected: Tensor,
    pub near_tie: Tensor,
    pub noise: Tensor,
}

impl CudaDraw {
    pub fn load() -> Result<Self, Failure> {
        // Initialize the CUDA runtime and ensure the driver context is current.
        let _activate = Tensor::empty([1], (Kind::Float, GPU));
        GuardedDraw::load().map(Self)
    }

    /// Compare the device-specific Philox mapping and guard decisions to ATen.
    /// This mutates the default CUDA generator; callers must serialize RNG use.
    pub fn validate_against_aten(&self) -> Result<bool, Failure> {
        for batch in [8, 16, 32] {
            let seed = 482_731 + batch;
            let rows = batch * 2;
            let logits = (Tensor::arange(rows * VOCABULARY as i64, (Kind::Float, GPU)) * 0.001)
                .sin()
                .view([rows, VOCABULARY as i64])
                * 4.0;
            let draws = [0, 1, 10, 29];
            let mut expected: Vec<Vec<Tensor>> = (0..draws.len()).map(|_| Vec::new()).collect();
            for group in 0..2 {
                tch::Cuda::manual_seed((seed + group) as u64);
                for index in 0..30 {
                    let noise = Tensor::empty([batch, VOCABULARY as i64], (Kind::Float, GPU))
                        .exponential_(1.0);
                    if let Some(slot) = draws.iter().position(|candidate| *candidate == index) {
                        expected[slot].push(noise);
                    }
                }
            }
            let probabilities = logits.softmax(-1, Kind::Float);
            for (slot, draw) in draws.into_iter().enumerate() {
                let noise = Tensor::cat(&expected[slot], 0);
                let (top, selected) = (&probabilities / &noise).topk(2, -1, true, true);
                let near_tie = top.select(-1, 1).ge_tensor(&(top.select(-1, 0) * 0.998));
                let actual = self.choose_logits(&logits, seed, batch, draw)?;
                if !actual.noise.equal(&noise)
                    || !actual.selected.equal(&selected.narrow(-1, 0, 1))
                    || !actual.near_tie.equal(&near_tie)
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// A seed batch starts at path zero. The full GPU dispatch can contain
    /// multiple seed batches and keeps their individual draw streams.
    pub fn choose_logits(
        &self,
        logits: &Tensor,
        first_seed: i64,
        seed_batch: i64,
        draw_index: i64,
    ) -> Result<Sampled, Failure> {
        self.choose(logits, first_seed, seed_batch, draw_index, true)
    }

    fn choose(
        &self,
        values: &Tensor,
        first_seed: i64,
        seed_batch: i64,
        draw_index: i64,
        logits: bool,
    ) -> Result<Sampled, Failure> {
        let size = values.size();
        if size.len() != 2
            || size[1] != VOCABULARY as i64
            || !(1..=1024).contains(&size[0])
            || values.device() != GPU
            || values.kind() != Kind::Float
            || !matches!(seed_batch, 8 | 16 | 32)
            || !(0..30).contains(&draw_index)
        {
            return Err(Failure {
                api: "invalid Kronos CUDA categorical tensor or seed batch",
                code: 1,
                diagnostic: None,
            });
        }
        let values = values.contiguous();
        let rows = size[0];
        let selected = Tensor::empty([rows, 1], (Kind::Int64, GPU));
        let near_tie = Tensor::empty([rows], (Kind::Bool, GPU));
        let noise = Tensor::empty([rows, VOCABULARY as i64], (Kind::Float, GPU));
        let request = DrawRequest {
            values: values.data_ptr() as u64,
            selected: selected.data_ptr() as u64,
            near_tie: near_tie.data_ptr() as u64,
            noise: noise.data_ptr() as u64,
            rows: rows as u32,
            legacy_batch: seed_batch as u32,
            first_path: 0,
            base_seed: first_seed as u64,
            draw_index: draw_index as u32,
            near_tie_margin: GUARD_MARGIN,
            logits,
        };
        // The native worker keeps ATen's default CUDA stream current. Using
        // that stream orders the kernel with logits generation and consumers.
        unsafe { self.0.launch(&request, null_mut()) }?;
        Ok(Sampled {
            selected,
            near_tie,
            noise,
        })
    }
}
