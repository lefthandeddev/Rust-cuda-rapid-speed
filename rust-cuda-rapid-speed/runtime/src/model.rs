use crate::cuda_draw::CudaDraw;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io, path::Path};
use tch::{Device, Kind, Tensor};

pub const DEVICE: Device = Device::Cuda(0);
const INT: (Kind, Device) = (Kind::Int64, DEVICE);
const FLOAT: (Kind, Device) = (Kind::Float, DEVICE);
pub const HORIZON: i64 = 15;
pub const CONTEXT: i64 = 512;
const MARGIN: f64 = 0.002;

#[derive(Deserialize)]
struct Config {
    d_model: i64,
    n_heads: i64,
    s1_bits: i64,
    s2_bits: i64,
    n_layers: Option<usize>,
    n_enc_layers: Option<usize>,
    n_dec_layers: Option<usize>,
}
#[derive(Deserialize)]
pub struct Pin {
    weights_sha256: String,
    config_git_blob: String,
    pub tokenizer: Option<String>,
}
#[derive(Deserialize)]
pub struct Pins {
    pub artifacts: HashMap<String, Pin>,
}

struct Weights(HashMap<String, Tensor>);
impl Weights {
    fn load(directory: &Path, pin: &Pin) -> crate::Result<(Self, Config)> {
        use std::io::Read;
        let config = std::fs::read(directory.join("config.json"))?;
        let mut blob = sha1::Sha1::new();
        blob.update(format!("blob {}\0", config.len()));
        blob.update(&config);
        if format!("{:x}", blob.finalize()) != pin.config_git_blob {
            return Err(format!("config hash mismatch: {directory:?}").into());
        }
        let path = directory.join("model.safetensors");
        let mut reader = io::BufReader::new(File::open(&path)?);
        let mut hash = Sha256::new();
        let mut chunk = vec![0; 1024 * 1024];
        loop {
            let count = reader.read(&mut chunk)?;
            if count == 0 {
                break;
            }
            hash.update(&chunk[..count]);
        }
        if format!("{:x}", hash.finalize()) != pin.weights_sha256 {
            return Err(format!("weights hash mismatch: {path:?}").into());
        }
        let tensors = Tensor::read_safetensors(path)?
            .into_iter()
            .map(|(name, value)| (name, value.to_device(DEVICE)))
            .collect();
        Ok((Self(tensors), serde_json::from_slice(&config)?))
    }

    fn get(&self, name: &str) -> &Tensor {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("missing pinned tensor {name}"))
    }

    fn linear(&self, name: &str, x: &Tensor) -> Tensor {
        x.linear(
            self.get(&format!("{name}.weight")),
            self.0.get(&format!("{name}.bias")),
        )
    }

    fn norm(&self, name: &str, x: &Tensor) -> Tensor {
        x * ((x * x).mean_dim([-1i64].as_slice(), true, Kind::Float) + 1e-5).rsqrt()
            * self.get(&format!("{name}.weight"))
    }
}

type Kv = (Tensor, Tensor);
type Cache = Vec<Kv>;

struct Block {
    block: String,
    attn: String,
    heads: i64,
    width: i64,
    cos: Tensor,
    sin: Tensor,
}
fn heads(x: Tensor, n: i64, width: i64) -> Tensor {
    let size = x.size();
    x.view([size[0], size[1], n, width]).transpose(1, 2)
}

fn merge_heads(x: Tensor) -> Tensor {
    x.transpose(1, 2).flatten(-2, -1)
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, causal: bool) -> Tensor {
    Tensor::scaled_dot_product_attention(q, k, v, mask, 0., causal, None, false)
}

impl Block {
    fn new(weights: &Weights, block: String, config: &Config) -> Self {
        let attn = format!("{block}.self_attn");
        let freq = weights.get(&format!("{attn}.rotary.inv_freq"));
        let positions = Tensor::arange(CONTEXT, FLOAT).unsqueeze(1);
        let phase = positions * freq;
        let phase = Tensor::cat(&[&phase, &phase], -1).unsqueeze(0).unsqueeze(0);
        Self {
            block,
            attn,
            heads: config.n_heads,
            width: config.d_model / config.n_heads,
            cos: phase.cos(),
            sin: phase.sin(),
        }
    }

    fn rotate(&self, x: Tensor, offset: i64, len: i64) -> Tensor {
        let parts = x.chunk(2, -1);
        let swapped = Tensor::cat(&[&parts[1].neg(), &parts[0]], -1);
        &x * self.cos.narrow(2, offset, len) + swapped * self.sin.narrow(2, offset, len)
    }

    fn forward(
        &self,
        weights: &Weights,
        x: Tensor,
        prefix: Option<&Kv>,
        mask: Option<&Tensor>,
        split: bool,
    ) -> (Tensor, Kv) {
        let offset = prefix.map_or(0, |(k, _)| k.size()[2]);
        let size = x.size();
        let (batch, len) = (size[0], size[1]);
        let hidden = weights.norm(&format!("{}.norm1", self.block), &x);
        let project = |name| {
            heads(
                weights.linear(&format!("{}.{name}_proj", self.attn), &hidden),
                self.heads,
                self.width,
            )
        };
        let q = self.rotate(project("q"), offset, len);
        let k = self.rotate(project("k"), offset, len);
        let v = project("v");
        let a = if let Some((prior_k, prior_v)) = prefix {
            if split {
                let suffix_mask = mask.map(|all| all.narrow(-1, offset, len));
                crate::split_attention::shared_efficient(
                    &q,
                    prior_k,
                    prior_v,
                    &k,
                    &v,
                    suffix_mask.as_ref(),
                )
                .expect("split attention")
            } else {
                let key = Tensor::cat(&[&prior_k.expand([batch, -1, -1, -1], false), &k], 2);
                let value = Tensor::cat(&[&prior_v.expand([batch, -1, -1, -1], false), &v], 2);
                attend(&q, &key, &value, mask, false)
            }
        } else {
            attend(&q, &k, &v, None, true)
        };
        let x = x + weights.linear(&format!("{}.out_proj", self.attn), &merge_heads(a));
        let hidden = weights.norm(&format!("{}.norm2", self.block), &x);
        let ffn = |name, input| weights.linear(&format!("{}.ffn.{name}", self.block), input);
        let gating = ffn("w1", &hidden).silu() * ffn("w3", &hidden);
        (x + ffn("w2", &gating), (k, v))
    }
}

fn prefill(weights: &Weights, blocks: &[Block], mut x: Tensor) -> (Tensor, Cache) {
    let mut cache = Vec::with_capacity(blocks.len());
    for block in blocks {
        let (state, kv) = block.forward(weights, x, None, None, false);
        x = state;
        cache.push(kv);
    }
    (x, cache)
}

fn extend(
    weights: &Weights,
    blocks: &[Block],
    mut x: Tensor,
    cache: &Cache,
    mask: &Tensor,
    split: bool,
) -> Tensor {
    for (block, kv) in blocks.iter().zip(cache) {
        (x, _) = block.forward(weights, x, Some(kv), Some(mask), split);
    }
    x
}

pub struct Model {
    weights: Weights,
    tokenizer: Weights,
    config: Config,
    blocks: Vec<Block>,
    encoder: Vec<Block>,
    decoder: Vec<Block>,
    bit_masks: [Tensor; 2],
}

struct Prefix {
    last: Tensor,
    cache: Cache,
    cross: Kv,
    mask: Tensor,
}

#[derive(Clone, Copy)]
pub struct DrawOptions<'a> {
    pub fused: Option<&'a CudaDraw>,
    pub selective_fallback: bool,
    pub split_attention: bool,
}

pub struct Prepared<'a> {
    model: &'a Model,
    s1: Tensor,
    s2: Tensor,
    stamps: Tensor,
    time: Tensor,
    prefix: Vec<Prefix>,
    decoder: Cache,
    decoder_mask: Tensor,
}

impl Model {
    pub fn load(cache: &Path, pins: &Pins, name: &str) -> crate::Result<Self> {
        let pin = pins.artifacts.get(name).ok_or("unknown model")?;
        let tokenizer_name = pin.tokenizer.as_ref().ok_or("missing tokenizer pin")?;
        let (weights, config) = Weights::load(&cache.join(name), pin)?;
        let (tokenizer, token_config) =
            Weights::load(&cache.join(tokenizer_name), &pins.artifacts[tokenizer_name])?;
        let blocks = (0..config.n_layers.ok_or("missing n_layers")?)
            .map(|i| Block::new(&weights, format!("transformer.{i}"), &config))
            .collect();
        let encoder = (1..token_config.n_enc_layers.ok_or("missing n_enc_layers")?)
            .map(|i| Block::new(&tokenizer, format!("encoder.{}", i - 1), &token_config))
            .collect();
        let decoder = (1..token_config.n_dec_layers.ok_or("missing n_dec_layers")?)
            .map(|i| Block::new(&tokenizer, format!("decoder.{}", i - 1), &token_config))
            .collect();
        let masks = |bits| {
            Tensor::from_slice(&(0..bits).map(|i| 1i64 << i).collect::<Vec<_>>()).to_device(DEVICE)
        };
        let bit_masks = [masks(config.s1_bits), masks(config.s2_bits)];
        Ok(Self {
            weights,
            tokenizer,
            config,
            blocks,
            encoder,
            decoder,
            bit_masks,
        })
    }

    fn embed(&self, first: &Tensor, second: &Tensor) -> Tensor {
        let scale = (self.config.d_model as f64).sqrt();
        let first = Tensor::embedding(
            self.weights.get("embedding.emb_s1.weight"),
            first,
            -1,
            false,
            false,
        );
        let second = Tensor::embedding(
            self.weights.get("embedding.emb_s2.weight"),
            second,
            -1,
            false,
            false,
        );
        self.weights.linear(
            "embedding.fusion_proj",
            &Tensor::cat(&[first * scale, second * scale], -1),
        )
    }

    fn time_embedding(&self, stamps: &Tensor) -> Tensor {
        let dim = ["minute", "hour", "weekday", "day", "month"];
        let lookup = |i: usize| {
            Tensor::embedding(
                self.weights
                    .get(&format!("time_emb.{}_embed.weight", dim[i])),
                &stamps.select(-1, i as i64),
                -1,
                false,
                false,
            )
        };
        lookup(1) + lookup(2) + lookup(3) + lookup(4) + lookup(0)
    }

    fn cross_proj(&self, name: &str, x: &Tensor) -> Tensor {
        // Kronos constructs DependencyAwareLayer with its default four heads.
        const CROSS_HEADS: i64 = 4;
        heads(
            self.weights
                .linear(&format!("dep_layer.cross_attn.{name}_proj"), x),
            CROSS_HEADS,
            self.config.d_model / CROSS_HEADS,
        )
    }

    fn cross_keys(&self, context: &Tensor) -> Kv {
        (self.cross_proj("k", context), self.cross_proj("v", context))
    }

    fn second_logits(&self, last: &Tensor, keys: &Kv, first: &Tensor) -> Tensor {
        self.second_logits_shared(last, keys, first, None)
    }

    fn second_logits_shared(
        &self,
        last: &Tensor,
        keys: &Kv,
        first: &Tensor,
        prefix: Option<&Kv>,
    ) -> Tensor {
        let sibling = Tensor::embedding(
            self.weights.get("embedding.emb_s1.weight"),
            first,
            -1,
            false,
            false,
        );
        let q = self.cross_proj("q", &sibling);
        let attended = match prefix {
            Some((k, v)) => {
                crate::split_attention::shared_efficient(&q, k, v, &keys.0, &keys.1, None)
                    .expect("split cross attention")
            }
            None => attend(&q, &keys.0, &keys.1, None, false),
        };
        let x = last
            + self
                .weights
                .linear("dep_layer.cross_attn.out_proj", &merge_heads(attended));
        self.weights
            .linear("head.proj_s2", &self.weights.norm("dep_layer.norm", &x))
            .select(1, -1)
    }

    fn encode(&self, x: &Tensor) -> (Tensor, Tensor) {
        let hidden = prefill(
            &self.tokenizer,
            &self.encoder,
            self.tokenizer.linear("embed", x),
        )
        .0;
        let z = self.tokenizer.linear("quant_embed", &hidden);
        let z = &z / z.norm_scalaropt_dim(2., [-1], true).clamp_min(1e-12);
        let signs = z.gt(0.).to_kind(Kind::Float) * 2. - 1.;
        let bits = (&z + (signs - &z)).ge(0.).to_kind(Kind::Int64);
        let pack = |offset, len, mask: &Tensor| {
            (bits.narrow(-1, offset, len) * mask).sum_dim_intlist(
                [-1i64].as_slice(),
                false,
                Kind::Int64,
            )
        };
        (
            pack(0, self.config.s1_bits, &self.bit_masks[0]),
            pack(self.config.s1_bits, self.config.s2_bits, &self.bit_masks[1]),
        )
    }

    fn decoder_input(&self, first: &Tensor, second: &Tensor) -> Tensor {
        let unpack =
            |token: &Tensor, mask: &Tensor| token.unsqueeze(-1).bitwise_and_tensor(mask).ne(0);
        let bits = Tensor::cat(
            &[
                unpack(first, &self.bit_masks[0]),
                unpack(second, &self.bit_masks[1]),
            ],
            -1,
        );
        let bits = (bits.to_kind(Kind::Float) * 2. - 1.)
            * (1. / ((self.config.s1_bits + self.config.s2_bits) as f64).sqrt());
        self.tokenizer.linear("post_quant_embed", &bits)
    }

    pub fn prepare(&self, context: &Tensor, stamps: Tensor) -> Prepared<'_> {
        let (s1, s2) = self.encode(context);
        let time = self.time_embedding(&stamps);
        let history_embed = self.embed(&s1, &s2) + time.narrow(1, 0, CONTEXT);
        let indices = Tensor::arange(CONTEXT, INT);
        let mask_at = |step| {
            indices
                .unsqueeze(0)
                .le_tensor(&indices.narrow(0, CONTEXT - step, step).unsqueeze(1))
        };
        let prefix = (0..HORIZON)
            .map(|step| {
                let (h, cache) = prefill(
                    &self.weights,
                    &self.blocks,
                    history_embed.narrow(1, step, CONTEXT - step),
                );
                let h = self.weights.norm("norm", &h);
                Prefix {
                    last: h.narrow(1, -1, 1),
                    cross: self.cross_keys(&h),
                    cache,
                    mask: mask_at(step),
                }
            })
            .collect();
        let decoder_input = self.decoder_input(
            &s1.narrow(1, HORIZON, CONTEXT - HORIZON),
            &s2.narrow(1, HORIZON, CONTEXT - HORIZON),
        );
        let (_, decoder) = prefill(&self.tokenizer, &self.decoder, decoder_input);
        Prepared {
            model: self,
            s1,
            s2,
            stamps,
            time,
            prefix,
            decoder,
            decoder_mask: mask_at(HORIZON),
        }
    }
}

fn choose(logits: &Tensor, noise: &Tensor) -> (Tensor, Tensor) {
    let scores = logits.softmax(-1, Kind::Float) / noise;
    let (top, ids) = scores.topk(2, -1, true, true);
    let tied = top
        .select(-1, 1)
        .ge_tensor(&(top.select(-1, 0) * (1. - MARGIN)));
    (ids.narrow(-1, 0, 1).contiguous(), tied)
}

fn exact_choice(logits: Tensor, noise: &Tensor) -> Tensor {
    (logits.softmax(-1, Kind::Float) / noise).argmax(-1, true)
}

fn expanded(x: &Tensor, batch: i64) -> Tensor {
    x.expand([batch, -1, -1, -1], false)
}

impl Prepared<'_> {
    fn exact_hidden(&self, first: &Tensor, second: &Tensor, step: i64, batch: i64) -> Tensor {
        let window = |history: &Tensor, future: &Tensor| {
            Tensor::cat(
                &[
                    history
                        .narrow(1, step, CONTEXT - step)
                        .expand([batch, -1], false),
                    future.narrow(1, 0, step),
                ],
                1,
            )
        };
        let stamps = self
            .stamps
            .narrow(1, step, CONTEXT)
            .expand([batch, -1, -1], false)
            .contiguous();
        let x = self
            .model
            .embed(&window(&self.s1, first), &window(&self.s2, second))
            + self.model.time_embedding(&stamps);
        self.model.weights.norm(
            "norm",
            &prefill(&self.model.weights, &self.model.blocks, x).0,
        )
    }

    fn draw_group(
        &self,
        seed: i64,
        batch: i64,
        groups: i64,
        options: DrawOptions<'_>,
    ) -> (Tensor, usize) {
        let model = self.model;
        let count = batch * groups;
        let first = Tensor::zeros([count, HORIZON], INT);
        let second = Tensor::zeros_like(&first);
        // Keep the original seed and RNG tensor shape for every archival path slot.
        let randomness: Vec<_> = (0..if options.fused.is_some() { 0 } else { groups })
            .map(|group| {
                tch::Cuda::manual_seed((seed + group) as u64);
                (0..2 * HORIZON)
                    .map(|_| {
                        Tensor::empty([batch, 1 << model.config.s1_bits], FLOAT).exponential_(1.)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut fallbacks = 0;
        for step in 0..HORIZON {
            let draw = |logits: Tensor, index: i64| {
                if let Some(kernel) = options.fused {
                    let result = kernel
                        .choose_logits(&logits, seed, batch, index)
                        .expect("CUDA draw kernel");
                    (result.selected, result.near_tie, result.noise)
                } else {
                    let noise = Tensor::cat(
                        &randomness
                            .iter()
                            .map(|rows| &rows[index as usize])
                            .collect::<Vec<_>>(),
                        0,
                    );
                    let (picks, ties) = choose(&logits, &noise);
                    (picks, ties, noise)
                }
            };
            let prefix = &self.prefix[step as usize];
            let (last, cross) = if step == 0 {
                (
                    prefix.last.expand([count, -1, -1], false),
                    (
                        expanded(&prefix.cross.0, count),
                        expanded(&prefix.cross.1, count),
                    ),
                )
            } else {
                let x = model.embed(&first.narrow(1, 0, step), &second.narrow(1, 0, step))
                    + self.time.narrow(1, CONTEXT, step);
                let suffix = model.weights.norm(
                    "norm",
                    &extend(
                        &model.weights,
                        &model.blocks,
                        x,
                        &prefix.cache,
                        &prefix.mask,
                        options.split_attention,
                    ),
                );
                let (k, v) = model.cross_keys(&suffix);
                (
                    suffix.narrow(1, -1, 1),
                    if options.split_attention {
                        (k, v)
                    } else {
                        (
                            Tensor::cat(&[expanded(&prefix.cross.0, count), k], 2),
                            Tensor::cat(&[expanded(&prefix.cross.1, count), v], 2),
                        )
                    },
                )
            };
            let next_logits = |first| {
                model.second_logits_shared(
                    &last,
                    &cross,
                    first,
                    (step > 0 && options.split_attention).then_some(&prefix.cross),
                )
            };
            let (picked1, tied1, noise1) = draw(
                model.weights.linear("head.proj_s1", &last).select(1, -1),
                2 * step,
            );
            if options.selective_fallback {
                let rows = tied1.nonzero().view([-1]);
                if rows.size()[0] > 0 {
                    let hidden = self.exact_hidden(
                        &first.index_select(0, &rows),
                        &second.index_select(0, &rows),
                        step,
                        rows.size()[0],
                    );
                    let logits = model.weights.linear("head.proj_s1", &hidden).select(1, -1);
                    let _ = picked1.shallow_clone().index_copy_(
                        0,
                        &rows,
                        &exact_choice(logits, &noise1.index_select(0, &rows)),
                    );
                    fallbacks += rows.size()[0] as usize;
                }
                let (picked2, tied2, noise2) = draw(next_logits(&picked1), 2 * step + 1);
                let rows = tied2.nonzero().view([-1]);
                if rows.size()[0] > 0 {
                    let hidden = self.exact_hidden(
                        &first.index_select(0, &rows),
                        &second.index_select(0, &rows),
                        step,
                        rows.size()[0],
                    );
                    let logits = model.second_logits(
                        &hidden.narrow(1, -1, 1),
                        &model.cross_keys(&hidden),
                        &picked1.index_select(0, &rows),
                    );
                    let _ = picked2.shallow_clone().index_copy_(
                        0,
                        &rows,
                        &exact_choice(logits, &noise2.index_select(0, &rows)),
                    );
                    fallbacks += rows.size()[0] as usize;
                }
                first.narrow(1, step, 1).copy_(&picked1);
                second.narrow(1, step, 1).copy_(&picked2);
                continue;
            }
            let mut exact: Vec<Option<Tensor>> = (0..groups).map(|_| None).collect();
            let flags = |tied: Tensor| -> Vec<i64> {
                Vec::try_from(
                    tied.view([groups, batch])
                        .any_dim(1, false)
                        .to_device(Device::Cpu)
                        .to_kind(Kind::Int64),
                )
                .unwrap()
            };
            for (group, flag) in flags(tied1).into_iter().enumerate() {
                if flag == 0 {
                    continue;
                }
                let offset = group as i64 * batch;
                let hidden = self.exact_hidden(
                    &first.narrow(0, offset, batch),
                    &second.narrow(0, offset, batch),
                    step,
                    batch,
                );
                let logits = model.weights.linear("head.proj_s1", &hidden).select(1, -1);
                picked1
                    .narrow(0, offset, batch)
                    .copy_(&exact_choice(logits, &noise1.narrow(0, offset, batch)));
                exact[group] = Some(hidden);
                fallbacks += 1;
            }
            let (picked2, tied2, noise2) = draw(next_logits(&picked1), 2 * step + 1);
            for (group, flag) in flags(tied2).into_iter().enumerate() {
                if flag == 0 {
                    continue;
                }
                let offset = group as i64 * batch;
                let hidden = exact[group].get_or_insert_with(|| {
                    self.exact_hidden(
                        &first.narrow(0, offset, batch),
                        &second.narrow(0, offset, batch),
                        step,
                        batch,
                    )
                });
                let logits = model.second_logits(
                    &hidden.narrow(1, -1, 1),
                    &model.cross_keys(hidden),
                    &picked1.narrow(0, offset, batch),
                );
                picked2
                    .narrow(0, offset, batch)
                    .copy_(&exact_choice(logits, &noise2.narrow(0, offset, batch)));
                fallbacks += 1;
            }
            first.narrow(1, step, 1).copy_(&picked1);
            second.narrow(1, step, 1).copy_(&picked2);
        }
        let x = model.decoder_input(&first, &second);
        (
            model.tokenizer.linear(
                "head",
                &extend(
                    &model.tokenizer,
                    &model.decoder,
                    x,
                    &self.decoder,
                    &self.decoder_mask,
                    options.split_attention,
                ),
            ),
            fallbacks,
        )
    }

    pub fn draw(
        &self,
        seed: i64,
        batch: i64,
        groups: i64,
        paths: i64,
        options: DrawOptions<'_>,
    ) -> (Tensor, usize) {
        assert!(batch > 0 && groups > 0 && paths % batch == 0);
        let mut output = Vec::new();
        let mut fallbacks = 0;
        let total = paths / batch;
        let mut start = 0;
        while start < total {
            let (forecast, count) =
                self.draw_group(seed + start, batch, groups.min(total - start), options);
            output.push(forecast);
            fallbacks += count;
            start += groups;
        }
        (Tensor::cat(&output, 0), fallbacks)
    }
}
