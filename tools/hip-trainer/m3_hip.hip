// Optimized Native AMD ROCm/HIP trainer kernels for Deft Reversi M3 (Direct128PwB6W2_16 / OPN3).
// v2: 8 boards/workgroup (256 threads = 8 Wave32s), LDS-cached head & hgrad (8x fewer global atomics),
//     zero FP64 atomics in hot kernel, and 2-slot ping-pong async superblock pipeline.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return (int)_e; \
    } \
} while (0)

static constexpr int M3_DIRS = 4;
static constexpr int M3_BLOCK = 32;
static constexpr int M3_SOURCE = 16;
static constexpr int M3_SECOND = 16;
static constexpr int M3_BUCKETS = 6;
static constexpr int PHASE_COUNT = 60;
static constexpr int N_PATTERNS = 14;
static constexpr int N_FEATURES = 56;
static constexpr int MAX_PAT_SQ = 10;
static constexpr int MOB_COUNT = 128;

static constexpr int OFF_B1 = 96;
static constexpr int OFF_W2 = 128;
static constexpr int OFF_B2 = 1152;
static constexpr int OFF_OUT = 1168;
static constexpr int OFF_BIAS = 1184;
static constexpr int HEAD_LEN = 1185;

static constexpr int B_WG = 8; // 8 boards (8 Wave32s = 256 threads) per workgroup
static constexpr int MAX_GROUPS = 16;
static constexpr uint32_t MAX_TOUCHED = 524288;

__constant__ uint8_t c_pat_nsq[N_PATTERNS];
__constant__ uint8_t c_pat_coords[N_PATTERNS][M3_DIRS][MAX_PAT_SQ];
__constant__ uint32_t c_pat_offsets[N_PATTERNS];

struct RawRecord {
    uint64_t player;
    uint64_t opponent;
    int8_t value;
    uint8_t pad[7];
};

struct GroupMeta {
    uint32_t phase;
    uint32_t count;
    uint32_t offset;
    float emb_lr;
    float dense_lr;
    float lin_lr;
};

struct M3HipState {
    uint32_t weight_count;
    uint32_t block_cap;
    uint32_t batch_size;
    float emb_decay;
    float dense_decay;
    float lin_l2;
    float huber_delta;
    bool update_linear;

    float* d_emb;
    float* d_emb_m;
    float* d_emb_v;
    uint32_t* d_emb_step;
    uint32_t* d_emb_seen;
    float* d_emb_grad;
    uint32_t* d_emb_hits;
    uint32_t* d_emb_touched;
    uint32_t* d_emb_touched_cnt;

    float* d_lin_w;
    float* d_lin_sq;
    uint32_t* d_lin_seen;
    float* d_lin_grad;
    float* d_lin_g2;
    uint32_t* d_lin_hits;
    uint32_t* d_lin_touched;
    uint32_t* d_lin_touched_cnt;
    uint32_t* d_lin_mirror;

    float* d_mob_w;
    float* d_mob_sq;
    uint32_t* d_mob_seen;
    float* d_mob_grad;
    float* d_mob_g2;
    uint32_t* d_mob_hits;

    float* d_bias_w;
    float* d_bias_sq;
    uint32_t* d_bias_seen;
    float* d_bias_grad;
    float* d_bias_g2;
    uint32_t* d_bias_hits;

    float* d_heads;
    float* d_head_m;
    float* d_head_v;
    uint64_t* d_head_step;
    float* d_head_grad;       // [MAX_GROUPS * HEAD_LEN]
    float* d_group_stats;     // [MAX_GROUPS * 4] (mae, hloss, nn_out, cnt)

    // 2 ping-pong slots for async H2D overlap
    RawRecord* d_records[2];
    GroupMeta* d_groups[2];
    float* d_bucket_emb_lr[2];
    float* d_phase_lin_lr[2];
    hipEvent_t slot_done[2];
    int cur_slot;

    double* d_metrics;
    double* d_phase_out_sum;
    uint64_t* d_phase_out_cnt;

    hipStream_t stream;
};

__device__ __forceinline__ uint64_t get_moves_gpu(uint64_t p, uint64_t o) {
    const uint64_t empty = ~(p | o);
    const uint64_t mh = o & 0x7e7e7e7e7e7e7e7eULL;
    uint64_t moves = 0ULL;
    {
        uint64_t f = mh & (p << 1); f |= mh & (f << 1);
        uint64_t pre = mh & (mh << 1); f |= pre & (f << 2); f |= pre & (f << 2);
        moves |= (f << 1);
        f = mh & (p >> 1); f |= mh & (f >> 1);
        pre = mh & (mh >> 1); f |= pre & (f >> 2); f |= pre & (f >> 2);
        moves |= (f >> 1);
    }
    {
        uint64_t f = o & (p << 8); f |= o & (f << 8);
        uint64_t pre = o & (o << 8); f |= pre & (f << 16); f |= pre & (f << 16);
        moves |= (f << 8);
        f = o & (p >> 8); f |= o & (f >> 8);
        pre = o & (o >> 8); f |= pre & (f >> 16); f |= pre & (f >> 16);
        moves |= (f >> 8);
    }
    {
        uint64_t f = mh & (p << 7); f |= mh & (f << 7);
        uint64_t pre = mh & (mh << 7); f |= pre & (f << 14); f |= pre & (f << 14);
        moves |= (f << 7);
        f = mh & (p >> 7); f |= mh & (f >> 7);
        pre = mh & (mh >> 7); f |= pre & (f >> 14); f |= pre & (f >> 14);
        moves |= (f >> 7);
    }
    {
        uint64_t f = mh & (p << 9); f |= mh & (f << 9);
        uint64_t pre = mh & (mh << 9); f |= pre & (f << 18); f |= pre & (f << 18);
        moves |= (f << 9);
        f = mh & (p >> 9); f |= mh & (f >> 9);
        pre = mh & (mh >> 9); f |= pre & (f >> 18); f |= pre & (f >> 18);
        moves |= (f >> 9);
    }
    return moves & empty;
}

__device__ __forceinline__ uint32_t extract_feature(uint64_t p, uint64_t o, int pat, int rot) {
    int nsq = c_pat_nsq[pat];
    uint32_t idx = 0;
    #pragma unroll
    for (int i = 0; i < MAX_PAT_SQ; ++i) {
        if (i < nsq) {
            uint8_t sq = c_pat_coords[pat][rot][i];
            uint32_t digit = (uint32_t)(2 * ((p >> sq) & 1ULL) + ((o >> sq) & 1ULL));
            idx = idx * 3u + digit;
        }
    }
    return c_pat_offsets[pat] + idx;
}

__device__ __forceinline__ float screlu(float x) {
    float c = fminf(fmaxf(x, 0.0f), 1.0f);
    return c * c;
}
__device__ __forceinline__ float screlu_grad(float x, float u) {
    return (x > 0.0f && x < 1.0f) ? (u * (2.0f * x)) : (u * 0.01f);
}
__device__ __forceinline__ float clip_grad(float x, float u) {
    return (x > 0.0f && x < 1.0f) ? u : (u * 0.01f);
}
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ void verify_features_kernel(
    int n,
    const uint64_t* players,
    const uint64_t* opps,
    uint32_t* out_pats,
    uint32_t* out_mob,
    uint8_t* out_globals
) {
    int b = blockIdx.x;
    if (b >= n) return;
    int lane = threadIdx.x;
    uint64_t p = players[b];
    uint64_t o = opps[b];
    if (lane < 28) {
        int f0 = lane, f1 = lane + 28;
        out_pats[b * N_FEATURES + f0] = extract_feature(p, o, f0 >> 2, f0 & 3);
        out_pats[b * N_FEATURES + f1] = extract_feature(p, o, f1 >> 2, f1 & 3);
    }
    if (lane == 0) {
        uint32_t own_m = __popcll(get_moves_gpu(p, o));
        uint32_t opp_m = __popcll(get_moves_gpu(o, p));
        uint32_t own_d = __popcll(p);
        out_mob[b] = 64u + own_m - opp_m;
        uint32_t g0 = own_m * 4u; if (g0 > 127u) g0 = 127u;
        uint32_t g1 = opp_m * 4u; if (g1 > 127u) g1 = 127u;
        uint32_t g2 = own_d * 2u; if (g2 > 127u) g2 = 127u;
        out_globals[b * 3 + 0] = (uint8_t)g0;
        out_globals[b * 3 + 1] = (uint8_t)g1;
        out_globals[b * 3 + 2] = (uint8_t)g2;
    }
}

// 8 boards per workgroup (256 threads = 8 Wave32s), LDS-cached head & hgrad, zero FP64 atomics!
// Grid: (num_groups * (chunk_size / B_WG)), Block: (B_WG * 32 = 256).
__global__ void __launch_bounds__(256, 2) m3_fwd_bwd_v2_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    uint32_t weight_count,
    float huber_delta,
    bool update_linear,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const uint32_t* __restrict__ lin_mirror,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ lin_w,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits,
    uint32_t* __restrict__ emb_seen,
    uint32_t* __restrict__ emb_touched,
    uint32_t* __restrict__ emb_touched_cnt,
    float* __restrict__ lin_grad,
    float* __restrict__ lin_g2,
    uint32_t* __restrict__ lin_hits,
    uint32_t* __restrict__ lin_touched,
    uint32_t* __restrict__ lin_touched_cnt,
    float* __restrict__ mob_grad,
    float* __restrict__ mob_g2,
    uint32_t* __restrict__ mob_hits,
    float* __restrict__ bias_grad,
    float* __restrict__ bias_g2,
    uint32_t* __restrict__ bias_hits
) {
    const int gid = blockIdx.x / wgs_per_group;
    const int wg_local = blockIdx.x % wgs_per_group;
    if (gid >= num_groups) return;

    const GroupMeta gm = groups[gid];
    const uint32_t base_rec = (uint32_t)chunk_start + (uint32_t)(wg_local * B_WG);
    if (base_rec >= gm.count) return;

    const int tid = threadIdx.x;       // 0..255
    const int wid = tid >> 5;          // 0..7 (board within workgroup)
    const int lane = tid & 31;         // 0..31 (channel / feature within Wave32)
    const uint32_t phase = gm.phase;
    const uint32_t bucket = (phase / 10u < (uint32_t)M3_BUCKETS) ? (phase / 10u) : (uint32_t)(M3_BUCKETS - 1);
    const uint32_t bucket_off = bucket * weight_count;
    const uint32_t phase_lin_off = phase * weight_count;

    __shared__ float s_head[HEAD_LEN];
    __shared__ float s_hgrad[HEAD_LEN];
    __shared__ uint32_t s_pat[B_WG][N_FEATURES];
    __shared__ float s_globals[B_WG][3];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_source[B_WG][M3_DIRS * M3_SOURCE];
    __shared__ float s_d2[B_WG][M3_DIRS * M3_SECOND];
    __shared__ float s_source_g[B_WG][M3_DIRS * M3_SOURCE];
    __shared__ float s_wg_stats[4]; // mae, hloss, nn_out, cnt

    // Cooperatively load head into LDS and zero s_hgrad!
    const float* __restrict__ g_head = heads + (size_t)phase * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += 256) {
        s_head[i] = g_head[i];
        s_hgrad[i] = 0.0f;
    }
    if (tid < 4) s_wg_stats[tid] = 0.0f;
    __syncthreads();

    const uint32_t rec_idx = base_rec + (uint32_t)wid;
    if (rec_idx < gm.count) {
        const RawRecord rec = records[gm.offset + rec_idx];
        const uint64_t p_bits = rec.player;
        const uint64_t o_bits = rec.opponent;
        const float target = (float)rec.value;

        // 1. Features (within Wave32 — lockstep, no cross-wave sync needed!)
        if (lane < 28) {
            int f0 = lane, f1 = lane + 28;
            s_pat[wid][f0] = extract_feature(p_bits, o_bits, f0 >> 2, f0 & 3);
            s_pat[wid][f1] = extract_feature(p_bits, o_bits, f1 >> 2, f1 & 3);
        }
        if (lane == 0) {
            uint32_t own_m = __popcll(get_moves_gpu(p_bits, o_bits));
            uint32_t opp_m = __popcll(get_moves_gpu(o_bits, p_bits));
            uint32_t own_d = __popcll(p_bits);
            s_mob[wid] = 64u + own_m - opp_m;
            uint32_t g0 = own_m * 4u; if (g0 > 127u) g0 = 127u;
            uint32_t g1 = opp_m * 4u; if (g1 > 127u) g1 = 127u;
            uint32_t g2 = own_d * 2u; if (g2 > 127u) g2 = 127u;
            s_globals[wid][0] = (float)g0 * (1.0f / 127.0f);
            s_globals[wid][1] = (float)g1 * (1.0f / 127.0f);
            s_globals[wid][2] = (float)g2 * (1.0f / 127.0f);
        }
        __builtin_amdgcn_wave_barrier();

        // 2. Linear prediction
        float lin_part = 0.0f;
        if (lane < 28) {
            uint32_t i0 = lin_mirror[s_pat[wid][lane]];
            uint32_t i1 = lin_mirror[s_pat[wid][lane + 28]];
            lin_part = lin_w[phase_lin_off + i0] + lin_w[phase_lin_off + i1];
        } else if (lane == 28) {
            lin_part = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];
        }
        float lin_pred = wave32_sum(lin_part);

        // 3. NN L1 accumulator (all 32 channels coalesced)
        const float g0 = s_globals[wid][0];
        const float g1 = s_globals[wid][1];
        const float g2 = s_globals[wid][2];
        const float base_k = s_head[OFF_B1 + lane]
            + g0 * s_head[0 * M3_BLOCK + lane]
            + g1 * s_head[1 * M3_BLOCK + lane]
            + g2 * s_head[2 * M3_BLOCK + lane];

        float pre0 = base_k, pre1 = base_k, pre2 = base_k, pre3 = base_k;
        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            uint32_t idx0 = bucket_off + s_pat[wid][pat * 4 + 0];
            uint32_t idx1 = bucket_off + s_pat[wid][pat * 4 + 1];
            uint32_t idx2 = bucket_off + s_pat[wid][pat * 4 + 2];
            uint32_t idx3 = bucket_off + s_pat[wid][pat * 4 + 3];
            pre0 += emb[(size_t)idx0 * M3_BLOCK + lane];
            pre1 += emb[(size_t)idx1 * M3_BLOCK + lane];
            pre2 += emb[(size_t)idx2 * M3_BLOCK + lane];
            pre3 += emb[(size_t)idx3 * M3_BLOCK + lane];
        }

        float h0 = fminf(fmaxf(pre0, 0.0f), 1.0f);
        float h1 = fminf(fmaxf(pre1, 0.0f), 1.0f);
        float h2 = fminf(fmaxf(pre2, 0.0f), 1.0f);
        float h3 = fminf(fmaxf(pre3, 0.0f), 1.0f);

        float h0_p = __shfl_xor(h0, 16, 32);
        float h1_p = __shfl_xor(h1, 16, 32);
        float h2_p = __shfl_xor(h2, 16, 32);
        float h3_p = __shfl_xor(h3, 16, 32);
        if (lane < 16) {
            s_source[wid][0 * 16 + lane] = h0 * h0_p;
            s_source[wid][1 * 16 + lane] = h1 * h1_p;
            s_source[wid][2 * 16 + lane] = h2 * h2_p;
            s_source[wid][3 * 16 + lane] = h3 * h3_p;
        }
        __builtin_amdgcn_wave_barrier();

        // 4. NN L2 (reads s_head from LDS!) + Output
        const int j = lane & 15;
        const int r_a = (lane >> 4) * 2;
        const int r_b = r_a + 1;
        const float b2_j = s_head[OFF_B2 + j];
        float p2_a = b2_j, p2_b = b2_j;
        for (int d = 0; d < 4; ++d) {
            const int src_base_a = ((d + r_a) & 3) * 16;
            const int src_base_b = ((d + r_b) & 3) * 16;
            const int w2_base = OFF_W2 + (d * 16) * 16 + j;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                float w = s_head[w2_base + s * 16];
                p2_a += s_source[wid][src_base_a + s] * w;
                p2_b += s_source[wid][src_base_b + s] * w;
            }
        }
        const float h2_a = screlu(p2_a);
        const float h2_b = screlu(p2_b);
        const float out_w_j = s_head[OFF_OUT + j];
        const float nn_out = wave32_sum((h2_a + h2_b) * out_w_j) + s_head[OFF_BIAS];

        // 5. Error & Huber gradient (accumulated in fast LDS s_wg_stats!)
        const float pred = lin_pred + nn_out;
        const float err = pred - target;
        const float grad = fminf(fmaxf(err, -huber_delta), huber_delta);

        if (lane == 0) {
            float abs_e = fabsf(err);
            float hloss = (abs_e <= huber_delta)
                ? (0.5f * abs_e * abs_e)
                : (huber_delta * (abs_e - 0.5f * huber_delta));
            atomicAdd(&s_wg_stats[0], abs_e);
            atomicAdd(&s_wg_stats[1], hloss);
            atomicAdd(&s_wg_stats[2], nn_out);
            atomicAdd(&s_wg_stats[3], 1.0f);
            atomicAdd(&s_hgrad[OFF_BIAS], grad);
        }

        // 6. Backward through output + L2 -> fast LDS atomicAdd into s_hgrad!
        const float d2_a = screlu_grad(p2_a, grad * out_w_j);
        const float d2_b = screlu_grad(p2_b, grad * out_w_j);
        s_d2[wid][r_a * 16 + j] = d2_a;
        s_d2[wid][r_b * 16 + j] = d2_b;

        float g_out_sum = grad * (h2_a + h2_b);
        g_out_sum += __shfl_xor(g_out_sum, 16, 32);
        float g_b2_sum = d2_a + d2_b;
        g_b2_sum += __shfl_xor(g_b2_sum, 16, 32);
        if (lane < 16) {
            atomicAdd(&s_hgrad[OFF_OUT + j], g_out_sum);
            atomicAdd(&s_hgrad[OFF_B2 + j], g_b2_sum);
        }

        for (int d = 0; d < 4; ++d) {
            const int src_base_a = ((d + r_a) & 3) * 16;
            const int src_base_b = ((d + r_b) & 3) * 16;
            const int w2_base = OFF_W2 + (d * 16) * 16 + j;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                float gw = d2_a * s_source[wid][src_base_a + s] + d2_b * s_source[wid][src_base_b + s];
                gw += __shfl_xor(gw, 16, 32);
                if (lane < 16) {
                    atomicAdd(&s_hgrad[w2_base + s * 16], gw);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // source_g from LDS s_head & s_d2 (zero atomics!)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int src_idx = lane + pass * 32;
            int sr = src_idx >> 4;
            int ss = src_idx & 15;
            float sg = 0.0f;
            for (int r = 0; r < 4; ++r) {
                int d = (sr - r) & 3;
                int k = d * 16 + ss;
                const float* w2_row = s_head + OFF_W2 + k * 16;
                const float* d2_row = &s_d2[wid][r * 16];
                #pragma unroll
                for (int jj = 0; jj < 16; ++jj) {
                    sg += d2_row[jj] * w2_row[jj];
                }
            }
            s_source_g[wid][src_idx] = sg;
        }
        __builtin_amdgcn_wave_barrier();

        // 7. Backward through pairwise + clip_grad -> LDS s_hgrad
        const int pj = lane & 15;
        const float din0 = clip_grad(pre0, s_source_g[wid][0 * 16 + pj] * h0_p);
        const float din1 = clip_grad(pre1, s_source_g[wid][1 * 16 + pj] * h1_p);
        const float din2 = clip_grad(pre2, s_source_g[wid][2 * 16 + pj] * h2_p);
        const float din3 = clip_grad(pre3, s_source_g[wid][3 * 16 + pj] * h3_p);

        const float din_sum = din0 + din1 + din2 + din3;
        atomicAdd(&s_hgrad[OFF_B1 + lane], din_sum);
        atomicAdd(&s_hgrad[0 * M3_BLOCK + lane], din_sum * g0);
        atomicAdd(&s_hgrad[1 * M3_BLOCK + lane], din_sum * g1);
        atomicAdd(&s_hgrad[2 * M3_BLOCK + lane], din_sum * g2);

        // 8. Sparse Embedding gradient scatter (coalesced Wave32 atomics)
        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            uint32_t idxs[4] = {
                s_pat[wid][pat * 4 + 0],
                s_pat[wid][pat * 4 + 1],
                s_pat[wid][pat * 4 + 2],
                s_pat[wid][pat * 4 + 3]
            };
            float dins[4] = {din0, din1, din2, din3};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t idx = idxs[r];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) {
                    if (idxs[prev] == idx) dup = true;
                }
                if (dup) continue;
                float g_val = dins[r];
                uint32_t cnt = 1u;
                for (int nxt = r + 1; nxt < 4; ++nxt) {
                    if (idxs[nxt] == idx) {
                        g_val += dins[nxt];
                        cnt += 1u;
                    }
                }
                uint32_t state = bucket_off + idx;
                atomicAdd(&emb_grad[(size_t)state * M3_BLOCK + lane], g_val);
                if (lane == 0) {
                    if (emb_seen[state] < 1000000000u) atomicAdd(&emb_seen[state], cnt);
                    if (atomicAdd(&emb_hits[state], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = state;
                    }
                }
            }
        }

        // 9. Sparse Linear gradient scatter
        if (update_linear) {
            if (lane < N_PATTERNS) {
                int pat = lane;
                uint32_t idxs[4] = {
                    lin_mirror[s_pat[wid][pat * 4 + 0]],
                    lin_mirror[s_pat[wid][pat * 4 + 1]],
                    lin_mirror[s_pat[wid][pat * 4 + 2]],
                    lin_mirror[s_pat[wid][pat * 4 + 3]]
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t idx = idxs[r];
                    bool dup = false;
                    for (int prev = 0; prev < r; ++prev) {
                        if (idxs[prev] == idx) dup = true;
                    }
                    if (dup) continue;
                    uint32_t times = 1u;
                    for (int nxt = r + 1; nxt < 4; ++nxt) {
                        if (idxs[nxt] == idx) times += 1u;
                    }
                    float lg = grad * (float)times;
                    uint32_t slot = phase_lin_off + idx;
                    atomicAdd(&lin_grad[slot], lg);
                    atomicAdd(&lin_g2[slot], lg * lg);
                    if (atomicAdd(&lin_hits[slot], 1u) == 0u) {
                        uint32_t pos = atomicAdd(lin_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) lin_touched[pos] = slot;
                    }
                }
            } else if (lane == 14) {
                uint32_t mslot = phase * MOB_COUNT + s_mob[wid];
                atomicAdd(&mob_grad[mslot], grad);
                atomicAdd(&mob_g2[mslot], grad * grad);
                atomicAdd(&mob_hits[mslot], 1u);
            } else if (lane == 15) {
                atomicAdd(&bias_grad[phase], grad);
                atomicAdd(&bias_g2[phase], grad * grad);
                atomicAdd(&bias_hits[phase], 1u);
            }
        }
    }

    // Flush LDS s_hgrad and s_wg_stats ONCE per 8 boards to global memory (8x fewer atomics)!
    __syncthreads();
    float* __restrict__ hgrad = head_grad + (size_t)gid * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += 256) {
        float v = s_hgrad[i];
        if (v != 0.0f) atomicAdd(&hgrad[i], v);
    }
    if (tid < 4) {
        atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
    }
}

__global__ void __launch_bounds__(32, 16) m3_update_emb_adamw_kernel(
    uint32_t weight_count,
    float emb_decay,
    const float* __restrict__ bucket_emb_lr,
    const uint32_t* __restrict__ emb_touched,
    const uint32_t* __restrict__ emb_touched_cnt,
    float* __restrict__ emb,
    float* __restrict__ emb_m,
    float* __restrict__ emb_v,
    uint32_t* __restrict__ emb_step,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits
) {
    uint32_t total = *emb_touched_cnt;
    if (total > MAX_TOUCHED) total = MAX_TOUCHED;
    const int lane = threadIdx.x;
    const float B1 = 0.9f;
    const float B2 = 0.999f;

    for (uint32_t t = blockIdx.x; t < total; t += gridDim.x) {
        uint32_t state = emb_touched[t];
        uint32_t hits = emb_hits[state];
        if (hits == 0u) continue;

        uint32_t bucket = state / weight_count;
        float lr = bucket_emb_lr[bucket];
        float decay_mul = 1.0f - lr * emb_decay;

        uint32_t step_n = emb_step[state];
        if (step_n < (1u << 20)) step_n += 1u;
        float c1 = 1.0f - powf(B1, (float)step_n);
        float c2 = 1.0f - powf(B2, (float)step_n);

        size_t off = (size_t)state * M3_BLOCK + lane;
        float gj = emb_grad[off] / (float)hits;
        float m = B1 * emb_m[off] + (1.0f - B1) * gj;
        float v = B2 * emb_v[off] + (1.0f - B2) * gj * gj;
        float step = (m / c1) / (sqrtf(v / c2) + 1e-8f);
        float e = emb[off] * decay_mul - lr * step;
        emb[off] = fminf(fmaxf(e, -1.0f), 1.0f);
        emb_m[off] = m;
        emb_v[off] = v;
        emb_grad[off] = 0.0f;

        if (lane == 0) {
            emb_step[state] = step_n;
            emb_hits[state] = 0u;
        }
    }
}

__global__ void m3_update_lin_adagrad_kernel(
    uint32_t weight_count,
    float l2,
    const float* __restrict__ phase_lin_lr,
    const uint32_t* __restrict__ lin_touched,
    const uint32_t* __restrict__ lin_touched_cnt,
    float* __restrict__ lin_w,
    float* __restrict__ lin_sq,
    uint32_t* __restrict__ lin_seen,
    float* __restrict__ lin_grad,
    float* __restrict__ lin_g2,
    uint32_t* __restrict__ lin_hits
) {
    uint32_t total = *lin_touched_cnt;
    if (total > MAX_TOUCHED) total = MAX_TOUCHED;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
        uint32_t slot = lin_touched[t];
        uint32_t hits = lin_hits[slot];
        if (hits == 0u) continue;
        uint32_t phase = slot / weight_count;
        float lr = phase_lin_lr[phase];
        float w = lin_w[slot];
        float gs = lin_grad[slot];
        float g2 = lin_g2[slot];
        float h = (float)hits;
        float g_eff = gs + h * l2 * w;
        float sq = lin_sq[slot] + g2 + 2.0f * l2 * w * gs + h * l2 * l2 * w * w;
        lin_sq[slot] = sq;
        lin_w[slot] = w - lr * g_eff / (sqrtf(sq) + 1e-8f);
        if (lin_seen[slot] < 1000000000u) lin_seen[slot] += hits;
        lin_grad[slot] = 0.0f;
        lin_g2[slot] = 0.0f;
        lin_hits[slot] = 0u;
    }
}

__global__ void m3_update_heads_and_reset_kernel(
    int num_groups,
    int chunk_start,
    int chunk_size,
    float dense_decay,
    float l2,
    bool update_linear,
    const GroupMeta* __restrict__ groups,
    float* __restrict__ heads,
    float* __restrict__ head_m,
    float* __restrict__ head_v,
    uint64_t* __restrict__ head_step,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    double* __restrict__ metrics,
    double* __restrict__ phase_out_sum,
    uint64_t* __restrict__ phase_out_cnt,
    float* __restrict__ mob_w,
    float* __restrict__ mob_sq,
    uint32_t* __restrict__ mob_seen,
    float* __restrict__ mob_grad,
    float* __restrict__ mob_g2,
    uint32_t* __restrict__ mob_hits,
    float* __restrict__ bias_w,
    float* __restrict__ bias_sq,
    uint32_t* __restrict__ bias_seen,
    float* __restrict__ bias_grad,
    float* __restrict__ bias_g2,
    uint32_t* __restrict__ bias_hits,
    uint32_t* __restrict__ emb_touched_cnt,
    uint32_t* __restrict__ lin_touched_cnt
) {
    int gid = blockIdx.x;
    if (gid == 0 && threadIdx.x == 0) {
        *emb_touched_cnt = 0u;
        *lin_touched_cnt = 0u;
    }
    if (gid >= num_groups) return;
    const GroupMeta gm = groups[gid];
    if ((uint32_t)chunk_start >= gm.count) return;
    uint32_t rem = gm.count - (uint32_t)chunk_start;
    uint32_t len = (rem < (uint32_t)chunk_size) ? rem : (uint32_t)chunk_size;
    float inv_len = 1.0f / (float)len;

    const uint32_t phase = gm.phase;
    const float dlr = gm.dense_lr;
    const float llr = gm.lin_lr;
    uint64_t step_n = head_step[phase] + 1ULL;
    const float B1 = 0.9f;
    const float B2 = 0.999f;
    float c1 = 1.0f - powf(B1, (float)step_n);
    float c2 = 1.0f - powf(B2, (float)step_n);

    float* h = heads + (size_t)phase * HEAD_LEN;
    float* hm = head_m + (size_t)phase * HEAD_LEN;
    float* hv = head_v + (size_t)phase * HEAD_LEN;
    float* hg = head_grad + (size_t)gid * HEAD_LEN;

    for (int i = threadIdx.x; i < HEAD_LEN; i += blockDim.x) {
        float w = h[i];
        bool has_decay = (i < OFF_B1) || (i >= OFF_W2 && i < OFF_B2) || (i >= OFF_OUT && i < OFF_BIAS);
        if (has_decay) w *= (1.0f - dlr * dense_decay);
        float g = hg[i] * inv_len;
        hg[i] = 0.0f;
        float m = B1 * hm[i] + (1.0f - B1) * g;
        float v = B2 * hv[i] + (1.0f - B2) * g * g;
        hm[i] = m;
        hv[i] = v;
        w -= dlr * (m / c1) / (sqrtf(v / c2) + 1e-8f);
        if (i < OFF_B1) {
            w = fminf(fmaxf(w, -127.0f / 64.0f), 127.0f / 64.0f);
        } else if (i < OFF_OUT) {
            w = fminf(fmaxf(w, -15.0f), 15.0f);
        }
        h[i] = w;
    }

    if (update_linear && threadIdx.x < MOB_COUNT) {
        uint32_t mslot = phase * MOB_COUNT + threadIdx.x;
        uint32_t hits = mob_hits[mslot];
        if (hits > 0u) {
            float w = mob_w[mslot];
            float gs = mob_grad[mslot];
            float g2 = mob_g2[mslot];
            float hf = (float)hits;
            float g_eff = gs + hf * l2 * w;
            float sq = mob_sq[mslot] + g2 + 2.0f * l2 * w * gs + hf * l2 * l2 * w * w;
            mob_sq[mslot] = sq;
            mob_w[mslot] = w - llr * g_eff / (sqrtf(sq) + 1e-8f);
            if (mob_seen[mslot] < 1000000000u) mob_seen[mslot] += hits;
            mob_grad[mslot] = 0.0f;
            mob_g2[mslot] = 0.0f;
            mob_hits[mslot] = 0u;
        }
    }

    if (threadIdx.x == 0) {
        head_step[phase] = step_n;
        // Fold per-group stats into epoch accumulators (only num_groups times per batch!)
        float st0 = group_stats[gid * 4 + 0];
        float st1 = group_stats[gid * 4 + 1];
        float st2 = group_stats[gid * 4 + 2];
        float st3 = group_stats[gid * 4 + 3];
        group_stats[gid * 4 + 0] = 0.0f;
        group_stats[gid * 4 + 1] = 0.0f;
        group_stats[gid * 4 + 2] = 0.0f;
        group_stats[gid * 4 + 3] = 0.0f;
        atomicAdd(&metrics[0], (double)st0);
        atomicAdd(&metrics[1], (double)st1);
        atomicAdd(&metrics[2], (double)st3);
        phase_out_sum[phase] += (double)st2;
        phase_out_cnt[phase] += (uint64_t)st3;

        if (update_linear) {
            uint32_t hits = bias_hits[phase];
            if (hits > 0u) {
                float w = bias_w[phase];
                float gs = bias_grad[phase];
                float g2 = bias_g2[phase];
                float hf = (float)hits;
                float g_eff = gs + hf * l2 * w;
                float sq = bias_sq[phase] + g2 + 2.0f * l2 * w * gs + hf * l2 * l2 * w * w;
                bias_sq[phase] = sq;
                bias_w[phase] = w - llr * g_eff / (sqrtf(sq) + 1e-8f);
                if (bias_seen[phase] < 1000000000u) bias_seen[phase] += hits;
                bias_grad[phase] = 0.0f;
                bias_g2[phase] = 0.0f;
                bias_hits[phase] = 0u;
            }
        }
    }
}

extern "C" {

int m3_hip_upload_pattern_tables(
    const uint8_t* pat_nsq,
    const uint8_t* pat_coords,
    const uint32_t* pat_offsets
) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_nsq), pat_nsq, N_PATTERNS));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_coords), pat_coords, N_PATTERNS * M3_DIRS * MAX_PAT_SQ));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_offsets), pat_offsets, N_PATTERNS * sizeof(uint32_t)));
    return 0;
}

int m3_hip_verify_features(
    int n,
    const uint64_t* h_players,
    const uint64_t* h_opps,
    uint32_t* h_out_pats,
    uint32_t* h_out_mob,
    uint8_t* h_out_globals
) {
    uint64_t *dp = nullptr, *do_ = nullptr;
    uint32_t *dpats = nullptr, *dmob = nullptr;
    uint8_t *dglob = nullptr;
    HIP_CHECK(hipMalloc(&dp, (size_t)n * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&do_, (size_t)n * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&dpats, (size_t)n * N_FEATURES * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&dmob, (size_t)n * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&dglob, (size_t)n * 3 * sizeof(uint8_t)));
    HIP_CHECK(hipMemcpy(dp, h_players, (size_t)n * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(do_, h_opps, (size_t)n * sizeof(uint64_t), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(verify_features_kernel, dim3(n), dim3(32), 0, 0, n, dp, do_, dpats, dmob, dglob);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_out_pats, dpats, (size_t)n * N_FEATURES * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_out_mob, dmob, (size_t)n * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_out_globals, dglob, (size_t)n * 3 * sizeof(uint8_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dp)); HIP_CHECK(hipFree(do_));
    HIP_CHECK(hipFree(dpats)); HIP_CHECK(hipFree(dmob)); HIP_CHECK(hipFree(dglob));
    return 0;
}

M3HipState* m3_hip_create(
    uint32_t weight_count,
    uint32_t block_cap,
    uint32_t batch_size,
    float emb_decay,
    float dense_decay,
    float lin_l2,
    float huber_delta,
    int update_linear,
    const uint32_t* h_lin_mirror,
    const float* h_init_emb,
    const float* h_init_heads,
    const float* h_init_bias
) {
    M3HipState* s = new M3HipState();
    memset(s, 0, sizeof(M3HipState));
    s->weight_count = weight_count;
    s->block_cap = block_cap;
    s->batch_size = batch_size;
    s->emb_decay = emb_decay;
    s->dense_decay = dense_decay;
    s->lin_l2 = lin_l2;
    s->huber_delta = huber_delta;
    s->update_linear = (update_linear != 0);

    size_t emb_states = (size_t)M3_BUCKETS * weight_count;
    size_t emb_floats = emb_states * M3_BLOCK;
    size_t lin_slots = (size_t)PHASE_COUNT * weight_count;
    size_t mob_slots = (size_t)PHASE_COUNT * MOB_COUNT;
    size_t head_floats = (size_t)PHASE_COUNT * HEAD_LEN;

    auto alloc_zero = [](void** ptr, size_t bytes) -> bool {
        if (hipMalloc(ptr, bytes) != hipSuccess) return false;
        if (hipMemset(*ptr, 0, bytes) != hipSuccess) return false;
        return true;
    };

    bool ok = true;
    ok &= (hipStreamCreate(&s->stream) == hipSuccess);
    ok &= alloc_zero((void**)&s->d_emb, emb_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_emb_m, emb_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_emb_v, emb_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_emb_step, emb_states * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_emb_seen, emb_states * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_emb_grad, emb_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_emb_hits, emb_states * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_emb_touched, MAX_TOUCHED * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_emb_touched_cnt, sizeof(uint32_t));

    ok &= alloc_zero((void**)&s->d_lin_w, lin_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_lin_sq, lin_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_lin_seen, lin_slots * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_lin_grad, lin_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_lin_g2, lin_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_lin_hits, lin_slots * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_lin_touched, MAX_TOUCHED * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_lin_touched_cnt, sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_lin_mirror, (size_t)weight_count * sizeof(uint32_t));

    ok &= alloc_zero((void**)&s->d_mob_w, mob_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_mob_sq, mob_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_mob_seen, mob_slots * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_mob_grad, mob_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_mob_g2, mob_slots * sizeof(float));
    ok &= alloc_zero((void**)&s->d_mob_hits, mob_slots * sizeof(uint32_t));

    ok &= alloc_zero((void**)&s->d_bias_w, PHASE_COUNT * sizeof(float));
    ok &= alloc_zero((void**)&s->d_bias_sq, PHASE_COUNT * sizeof(float));
    ok &= alloc_zero((void**)&s->d_bias_seen, PHASE_COUNT * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_bias_grad, PHASE_COUNT * sizeof(float));
    ok &= alloc_zero((void**)&s->d_bias_g2, PHASE_COUNT * sizeof(float));
    ok &= alloc_zero((void**)&s->d_bias_hits, PHASE_COUNT * sizeof(uint32_t));

    ok &= alloc_zero((void**)&s->d_heads, head_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_head_m, head_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_head_v, head_floats * sizeof(float));
    ok &= alloc_zero((void**)&s->d_head_step, PHASE_COUNT * sizeof(uint64_t));
    ok &= alloc_zero((void**)&s->d_head_grad, (size_t)MAX_GROUPS * HEAD_LEN * sizeof(float));
    ok &= alloc_zero((void**)&s->d_group_stats, (size_t)MAX_GROUPS * 4 * sizeof(float));

    for (int slot = 0; slot < 2; ++slot) {
        ok &= alloc_zero((void**)&s->d_records[slot], (size_t)MAX_GROUPS * block_cap * sizeof(RawRecord));
        ok &= alloc_zero((void**)&s->d_groups[slot], MAX_GROUPS * sizeof(GroupMeta));
        ok &= alloc_zero((void**)&s->d_bucket_emb_lr[slot], M3_BUCKETS * sizeof(float));
        ok &= alloc_zero((void**)&s->d_phase_lin_lr[slot], PHASE_COUNT * sizeof(float));
        ok &= (hipEventCreateWithFlags(&s->slot_done[slot], hipEventDisableTiming) == hipSuccess);
        ok &= (hipEventRecord(s->slot_done[slot], s->stream) == hipSuccess);
    }

    ok &= alloc_zero((void**)&s->d_metrics, 3 * sizeof(double));
    ok &= alloc_zero((void**)&s->d_phase_out_sum, PHASE_COUNT * sizeof(double));
    ok &= alloc_zero((void**)&s->d_phase_out_cnt, PHASE_COUNT * sizeof(uint64_t));

    if (!ok) {
        fprintf(stderr, "m3_hip_create: allocation failed\n");
        return nullptr;
    }

    (void)hipMemcpy(s->d_lin_mirror, h_lin_mirror, (size_t)weight_count * sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_emb, h_init_emb, emb_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_heads, h_init_heads, head_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_bias_w, h_init_bias, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice);
    (void)hipDeviceSynchronize();
    return s;
}

int m3_hip_load_linear(
    M3HipState* s,
    const float* h_lin_w,
    const float* h_mob_w,
    float sq_prior
) {
    size_t lin_slots = (size_t)PHASE_COUNT * s->weight_count;
    size_t mob_slots = (size_t)PHASE_COUNT * MOB_COUNT;
    HIP_CHECK(hipMemcpy(s->d_lin_w, h_lin_w, lin_slots * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(s->d_mob_w, h_mob_w, mob_slots * sizeof(float), hipMemcpyHostToDevice));
    if (sq_prior > 0.0f) {
        std::vector<float> lsq(lin_slots, sq_prior);
        std::vector<float> msq(mob_slots, sq_prior);
        std::vector<float> bsq(PHASE_COUNT, sq_prior);
        HIP_CHECK(hipMemcpy(s->d_lin_sq, lsq.data(), lin_slots * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(s->d_mob_sq, msq.data(), mob_slots * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(s->d_bias_sq, bsq.data(), PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipDeviceSynchronize());
    return 0;
}

int m3_hip_reset_epoch_stats(M3HipState* s) {
    HIP_CHECK(hipMemsetAsync(s->d_metrics, 0, 3 * sizeof(double), s->stream));
    HIP_CHECK(hipMemsetAsync(s->d_phase_out_sum, 0, PHASE_COUNT * sizeof(double), s->stream));
    HIP_CHECK(hipMemsetAsync(s->d_phase_out_cnt, 0, PHASE_COUNT * sizeof(uint64_t), s->stream));
    return 0;
}

// Asynchronous 2-slot ping-pong superblock submission: overlaps CPU I/O+shuffle with GPU compute!
int m3_hip_train_superblock(
    M3HipState* s,
    int num_groups,
    const GroupMeta* h_groups,
    const RawRecord* h_records,
    uint32_t total_records,
    const float* h_bucket_emb_lr,
    const float* h_phase_lin_lr
) {
    if (num_groups <= 0 || num_groups > MAX_GROUPS) return -1;
    uint32_t max_count = 0;
    for (int g = 0; g < num_groups; ++g) {
        if (h_groups[g].count > max_count) max_count = h_groups[g].count;
    }

    int slot = s->cur_slot;
    s->cur_slot ^= 1;

    // Wait only for THIS slot to be free (previous slot may still be executing on GPU!).
    HIP_CHECK(hipEventSynchronize(s->slot_done[slot]));

    HIP_CHECK(hipMemcpyAsync(s->d_groups[slot], h_groups, (size_t)num_groups * sizeof(GroupMeta), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_records[slot], h_records, (size_t)total_records * sizeof(RawRecord), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_bucket_emb_lr[slot], h_bucket_emb_lr, M3_BUCKETS * sizeof(float), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_phase_lin_lr[slot], h_phase_lin_lr, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice, s->stream));

    int chunk = (int)s->batch_size;
    int wgs_per_group = (chunk + B_WG - 1) / B_WG;

    for (uint32_t start = 0; start < max_count; start += (uint32_t)chunk) {
        hipLaunchKernelGGL(
            m3_fwd_bwd_v2_kernel,
            dim3(num_groups * wgs_per_group), dim3(B_WG * 32), 0, s->stream,
            num_groups, (int)start, wgs_per_group,
            s->weight_count, s->huber_delta, s->update_linear,
            s->d_groups[slot], s->d_records[slot], s->d_lin_mirror,
            s->d_emb, s->d_heads, s->d_lin_w, s->d_mob_w, s->d_bias_w,
            s->d_head_grad, s->d_group_stats,
            s->d_emb_grad, s->d_emb_hits, s->d_emb_seen, s->d_emb_touched, s->d_emb_touched_cnt,
            s->d_lin_grad, s->d_lin_g2, s->d_lin_hits, s->d_lin_touched, s->d_lin_touched_cnt,
            s->d_mob_grad, s->d_mob_g2, s->d_mob_hits,
            s->d_bias_grad, s->d_bias_g2, s->d_bias_hits
        );
        hipLaunchKernelGGL(
            m3_update_emb_adamw_kernel,
            dim3(1024), dim3(32), 0, s->stream,
            s->weight_count, s->emb_decay, s->d_bucket_emb_lr[slot],
            s->d_emb_touched, s->d_emb_touched_cnt,
            s->d_emb, s->d_emb_m, s->d_emb_v, s->d_emb_step,
            s->d_emb_grad, s->d_emb_hits
        );
        if (s->update_linear) {
            hipLaunchKernelGGL(
                m3_update_lin_adagrad_kernel,
                dim3(512), dim3(64), 0, s->stream,
                s->weight_count, s->lin_l2, s->d_phase_lin_lr[slot],
                s->d_lin_touched, s->d_lin_touched_cnt,
                s->d_lin_w, s->d_lin_sq, s->d_lin_seen,
                s->d_lin_grad, s->d_lin_g2, s->d_lin_hits
            );
        }
        hipLaunchKernelGGL(
            m3_update_heads_and_reset_kernel,
            dim3(num_groups), dim3(256), 0, s->stream,
            num_groups, (int)start, chunk, s->dense_decay, s->lin_l2, s->update_linear,
            s->d_groups[slot],
            s->d_heads, s->d_head_m, s->d_head_v, s->d_head_step, s->d_head_grad,
            s->d_group_stats, s->d_metrics, s->d_phase_out_sum, s->d_phase_out_cnt,
            s->d_mob_w, s->d_mob_sq, s->d_mob_seen, s->d_mob_grad, s->d_mob_g2, s->d_mob_hits,
            s->d_bias_w, s->d_bias_sq, s->d_bias_seen, s->d_bias_grad, s->d_bias_g2, s->d_bias_hits,
            s->d_emb_touched_cnt, s->d_lin_touched_cnt
        );
    }
    HIP_CHECK(hipEventRecord(s->slot_done[slot], s->stream));
    return 0;
}

int m3_hip_download_epoch(
    M3HipState* s,
    double* h_metrics,
    double* h_phase_out_sum,
    uint64_t* h_phase_out_cnt,
    float* h_emb,
    uint32_t* h_emb_seen,
    float* h_heads,
    float* h_lin_w,
    uint32_t* h_lin_seen,
    float* h_mob_w,
    uint32_t* h_mob_seen,
    float* h_bias_w,
    uint32_t* h_bias_seen
) {
    size_t emb_states = (size_t)M3_BUCKETS * s->weight_count;
    size_t lin_slots = (size_t)PHASE_COUNT * s->weight_count;
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_metrics, s->d_metrics, 3 * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_phase_out_sum, s->d_phase_out_sum, PHASE_COUNT * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_phase_out_cnt, s->d_phase_out_cnt, PHASE_COUNT * sizeof(uint64_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_emb, s->d_emb, emb_states * M3_BLOCK * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_emb_seen, s->d_emb_seen, emb_states * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_heads, s->d_heads, (size_t)PHASE_COUNT * HEAD_LEN * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lin_w, s->d_lin_w, lin_slots * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lin_seen, s->d_lin_seen, lin_slots * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_w, s->d_mob_w, (size_t)PHASE_COUNT * MOB_COUNT * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_seen, s->d_mob_seen, (size_t)PHASE_COUNT * MOB_COUNT * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_bias_w, s->d_bias_w, PHASE_COUNT * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_bias_seen, s->d_bias_seen, PHASE_COUNT * sizeof(uint32_t), hipMemcpyDeviceToHost));
    return 0;
}

int m3_hip_upload_recentered(
    M3HipState* s,
    const float* h_heads,
    const float* h_lin_w,
    const float* h_mob_w,
    const float* h_bias_w
) {
    size_t lin_slots = (size_t)PHASE_COUNT * s->weight_count;
    HIP_CHECK(hipMemcpy(s->d_heads, h_heads, (size_t)PHASE_COUNT * HEAD_LEN * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(s->d_lin_w, h_lin_w, lin_slots * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(s->d_mob_w, h_mob_w, (size_t)PHASE_COUNT * MOB_COUNT * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(s->d_bias_w, h_bias_w, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
    return 0;
}

void m3_hip_destroy(M3HipState* s) {
    if (!s) return;
    (void)hipStreamDestroy(s->stream);
    for (int slot = 0; slot < 2; ++slot) {
        (void)hipEventDestroy(s->slot_done[slot]);
        (void)hipFree(s->d_records[slot]);
        (void)hipFree(s->d_groups[slot]);
        (void)hipFree(s->d_bucket_emb_lr[slot]);
        (void)hipFree(s->d_phase_lin_lr[slot]);
    }
    (void)hipFree(s->d_emb); (void)hipFree(s->d_emb_m); (void)hipFree(s->d_emb_v);
    (void)hipFree(s->d_emb_step); (void)hipFree(s->d_emb_seen);
    (void)hipFree(s->d_emb_grad); (void)hipFree(s->d_emb_hits);
    (void)hipFree(s->d_emb_touched); (void)hipFree(s->d_emb_touched_cnt);
    (void)hipFree(s->d_lin_w); (void)hipFree(s->d_lin_sq); (void)hipFree(s->d_lin_seen);
    (void)hipFree(s->d_lin_grad); (void)hipFree(s->d_lin_g2); (void)hipFree(s->d_lin_hits);
    (void)hipFree(s->d_lin_touched); (void)hipFree(s->d_lin_touched_cnt); (void)hipFree(s->d_lin_mirror);
    (void)hipFree(s->d_mob_w); (void)hipFree(s->d_mob_sq); (void)hipFree(s->d_mob_seen);
    (void)hipFree(s->d_mob_grad); (void)hipFree(s->d_mob_g2); (void)hipFree(s->d_mob_hits);
    (void)hipFree(s->d_bias_w); (void)hipFree(s->d_bias_sq); (void)hipFree(s->d_bias_seen);
    (void)hipFree(s->d_bias_grad); (void)hipFree(s->d_bias_g2); (void)hipFree(s->d_bias_hits);
    (void)hipFree(s->d_heads); (void)hipFree(s->d_head_m); (void)hipFree(s->d_head_v);
    (void)hipFree(s->d_head_step); (void)hipFree(s->d_head_grad); (void)hipFree(s->d_group_stats);
    (void)hipFree(s->d_metrics); (void)hipFree(s->d_phase_out_sum); (void)hipFree(s->d_phase_out_cnt);
    delete s;
}

} // extern "C"
