namespace {
constexpr int vocabulary = 1024;
constexpr int threads = 256;
using u64 = unsigned long long;

struct Pair {
    float first_score;
    float second_score;
    int first_token;
    int second_token;
};

__device__ void offer(Pair& pair, float score, int token) {
    if (score > pair.first_score || (score == pair.first_score && token < pair.first_token)) {
        pair.second_score = pair.first_score;
        pair.second_token = pair.first_token;
        pair.first_score = score;
        pair.first_token = token;
    } else if (score > pair.second_score || (score == pair.second_score && token < pair.second_token)) {
        pair.second_score = score;
        pair.second_token = token;
    }
}

__device__ Pair warp_top_two(Pair pair) {
    for (int lane = 16; lane > 0; lane >>= 1) {
        Pair other{
            __shfl_down_sync(0xffffffff, pair.first_score, lane),
            __shfl_down_sync(0xffffffff, pair.second_score, lane),
            __shfl_down_sync(0xffffffff, pair.first_token, lane),
            __shfl_down_sync(0xffffffff, pair.second_token, lane)
        };
        if ((threadIdx.x % 32) + lane < 32) {
            offer(pair, other.first_score, other.first_token);
            offer(pair, other.second_score, other.second_token);
        }
    }
    return pair;
}

__device__ float warp_max(float value) {
    for (int lane = 16; lane > 0; lane >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, lane));
    }
    return value;
}

// ATen launches one CUDA thread for each element of a contiguous B x 1024
// float32 tensor for the qualified batches (8, 16, 32) on the RTX 3060 Ti.
// Each thread takes the first lane of curand_uniform4 and each full draw
// advances the generator's 32-bit offset by four.
__device__ float noise_at(u64 seed, unsigned subsequence, unsigned draw) {
    unsigned a = draw, b = 0, c = subsequence, d = 0;
    unsigned key0 = unsigned(seed), key1 = unsigned(seed >> 32);
    // The first 32-bit lane of Philox4x32-10, as used by cuRAND.
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        unsigned low0 = 0xd2511f53u * a;
        unsigned low1 = 0xcd9e8d57u * c;
        unsigned next_a = __umulhi(0xcd9e8d57u, c) ^ b ^ key0;
        unsigned next_c = __umulhi(0xd2511f53u, a) ^ d ^ key1;
        a = next_a;
        b = low1;
        c = next_c;
        d = low0;
        key0 += 0x9e3779b9u;
        key1 += 0xbb67ae85u;
    }
    float uniform = __fmaf_rn(__uint2float_rn(a), 0x1p-32f, 0x1p-33f);
    constexpr float half_epsilon = 0x1p-24f;
    return uniform >= 1.0f - half_epsilon ? half_epsilon : -__logf(uniform);
}
}
extern "C" __global__ void kronos_guarded_draw(
    const float* values, long long* selected, unsigned char* near_tie, float* noise,
    u64 base_seed, unsigned draw_index, unsigned legacy_batch, unsigned first_path,
    float near_tie_margin, int logits_mode
) {
    __shared__ float warp_maxima[threads / 32];
    __shared__ Pair warp_pairs[threads / 32];
    const auto row = blockIdx.x;
    const auto lane = threadIdx.x % 32;
    const auto warp = threadIdx.x / 32;
    const auto path = first_path + row;
    const auto seed = base_seed + path / legacy_batch;
    const auto legacy_row = path % legacy_batch;
    float max_logit = 0.0f;
    if (logits_mode) {
        float local_max = -__int_as_float(0x7f800000);
        for (int token = threadIdx.x; token < vocabulary; token += threads) {
            local_max = fmaxf(local_max, values[row * vocabulary + token]);
        }
        local_max = warp_max(local_max);
        if (lane == 0) warp_maxima[warp] = local_max;
        __syncthreads();
        max_logit = warp_maxima[0];
        for (int i = 1; i < threads / 32; ++i) max_logit = fmaxf(max_logit, warp_maxima[i]);
    }
    Pair local{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), vocabulary, vocabulary};
    for (int token = threadIdx.x; token < vocabulary; token += threads) {
        const auto i = row * vocabulary + token;
        const float draw = noise_at(seed, legacy_row * vocabulary + token, draw_index);
        if (noise) noise[i] = draw;
        const float value = logits_mode ? expf(values[i] - max_logit) : values[i];
        offer(local, value / draw, token);
    }
    local = warp_top_two(local);
    if (lane == 0) warp_pairs[warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        Pair result{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), vocabulary, vocabulary};
        for (int i = 0; i < threads / 32; ++i) {
            auto pair = warp_pairs[i];
            offer(result, pair.first_score, pair.first_token);
            offer(result, pair.second_score, pair.second_token);
        }
        selected[row] = result.first_token;
        near_tie[row] = result.second_score >= result.first_score * (1.f - near_tie_margin);
    }
}
