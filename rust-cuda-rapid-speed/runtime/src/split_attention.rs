use tch::{Kind, TchError, Tensor};

fn suffix_scores(query: &Tensor, key: &Tensor, mask: Option<&Tensor>, scale: f64) -> Tensor {
    let scores = query.matmul(&key.transpose(-2, -1)) * scale;
    match mask {
        Some(mask) => scores.masked_fill(&mask.logical_not(), f64::NEG_INFINITY),
        None => scores,
    }
}

/// Applies attention over one shared prefix and path-specific suffixes.
/// Inputs use [path, head, position, width]. Prefix inputs have one path.
/// Any boolean mask applies only to the suffix, with true meaning visible.
pub fn shared_bmm(
    query: &Tensor,
    prefix_key: &Tensor,
    prefix_value: &Tensor,
    suffix_key: &Tensor,
    suffix_value: &Tensor,
    suffix_mask: Option<&Tensor>,
) -> Tensor {
    let (paths, heads, queries, width) = query.size4().unwrap();
    let prefix_len = prefix_key.size()[2];
    let suffix_len = suffix_key.size()[2];
    let scale = 1.0 / (width as f64).sqrt();
    let packed = query
        .transpose(0, 1)
        .contiguous()
        .view([heads, paths * queries, width]);
    let prefix_scores = packed.bmm(&prefix_key.squeeze_dim(0).transpose(-2, -1)) * scale;
    let prefix_scores = prefix_scores.view([heads, paths, queries, prefix_len]);
    let suffix_scores = suffix_scores(query, suffix_key, suffix_mask, scale).transpose(0, 1);
    let probability = Tensor::cat(&[prefix_scores, suffix_scores], -1).softmax(-1, Kind::Float);
    let prefix_probability =
        probability
            .narrow(-1, 0, prefix_len)
            .view([heads, paths * queries, prefix_len]);
    let prefix_output = prefix_probability
        .bmm(&prefix_value.squeeze_dim(0))
        .view([heads, paths, queries, width])
        .transpose(0, 1);
    let suffix_probability = probability
        .narrow(-1, prefix_len, suffix_len)
        .transpose(0, 1);
    prefix_output + suffix_probability.matmul(suffix_value)
}

/// Uses ATen's memory-efficient CUDA attention for the packed shared prefix.
/// The returned prefix log normalizer supplies its correct mixture weight.
pub fn shared_efficient(
    query: &Tensor,
    prefix_key: &Tensor,
    prefix_value: &Tensor,
    suffix_key: &Tensor,
    suffix_value: &Tensor,
    suffix_mask: Option<&Tensor>,
) -> Result<Tensor, TchError> {
    let (paths, heads, queries, width) = query.size4()?;
    let scale = 1.0 / (width as f64).sqrt();
    let packed = query
        .transpose(0, 1)
        .contiguous()
        .view([1, heads, paths * queries, width]);
    let result = Tensor::f_internal_scaled_dot_product_efficient_attention(
        &packed,
        prefix_key,
        prefix_value,
        None::<&Tensor>,
        true,
        0.0,
        false,
        Some(scale),
    );
    let (prefix_output, prefix_lse, _, _) = match result {
        Ok(value) => value,
        Err(_) => {
            return Ok(shared_bmm(
                query,
                prefix_key,
                prefix_value,
                suffix_key,
                suffix_value,
                suffix_mask,
            ));
        }
    };
    let prefix_output = prefix_output
        .reshape([heads, paths, queries, width])
        .transpose(0, 1);
    // ATen can pad the log normalizer's sequence dimension to kernel alignment.
    let prefix_lse = prefix_lse
        .narrow(-1, 0, paths * queries)
        .reshape([heads, paths, queries])
        .transpose(0, 1);
    let suffix_scores = suffix_scores(query, suffix_key, suffix_mask, scale);
    let suffix_lse = suffix_scores.logsumexp([-1], false);
    let suffix_output = suffix_scores.softmax(-1, Kind::Float).matmul(suffix_value);
    let weight = (prefix_lse - suffix_lse).sigmoid().unsqueeze(-1);
    Ok(&prefix_output * &weight + suffix_output * (1.0 - weight))
}
