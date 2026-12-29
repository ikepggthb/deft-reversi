// Ultra-fast LDS-cached AMD ROCm/HIP trainer for Deft Reversi Pure NNUE (OPN4).
// Supports configurable (MAIN_DIM, SKIP_DIM) widths, arbitrary n_buckets (default 6, up to 60),
// optional Phase FiLM, 3 lightweight globals (my_m, opp_m, my_discs), and ZERO linear table!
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

static constexpr int PN_DIRS = 4;
static constexpr int PN_GLOBALS = 3;
static constexpr int PHASE_COUNT = 60;
static constexpr int N_PATTERNS = 14;
static constexpr int N_FEATURES = 56;
static constexpr int MAX_PAT_SQ = 10;
static constexpr int MOB_COUNT = 128;
static constexpr int MAX_GROUPS = 16;
static constexpr int MAX_BUCKETS = 60;
static constexpr uint32_t MAX_TOUCHED = 524288;
static constexpr int PN_SLOT_PATS[2][7] = {
    {0, 1, 4, 8, 9, 11, 12},
    {2, 3, 5, 6, 7, 10, 13},
};
static constexpr int PN_PAT_SLOT[14] = {0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1};

__constant__ uint8_t cp_pat_nsq[N_PATTERNS];
__constant__ uint8_t cp_pat_coords[N_PATTERNS][PN_DIRS][MAX_PAT_SQ];
__constant__ uint32_t cp_pat_offsets[N_PATTERNS];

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

struct PureNnueState {
    int arch_id;
    int main_dim;
    int skip_dim;
    int stride;
    int n_buckets;
    int use_film;
    int n_slots;
    int w2_dim;
    int shared_skip;
    int parity_buckets;
    int ord_pw;
    int ord_phase_start;
    int ord_num_phases;
    int head_len;
    int b_wg;
    uint32_t weight_count;
    uint32_t block_cap;
    uint32_t batch_size;
    float emb_decay;
    float dense_decay;
    float lin_l2;
    float huber_delta;

    float* d_emb;
    float* d_emb_m;
    float* d_emb_v;
    uint32_t* d_emb_step;
    uint32_t* d_emb_seen;
    float* d_emb_grad;
    uint32_t* d_emb_hits;
    uint32_t* d_emb_touched;
    uint32_t* d_emb_touched_cnt;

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
    float* d_head_grad;
    float* d_group_stats;

    RawRecord* d_records[2];
    GroupMeta* d_groups[2];
    float* d_bucket_emb_lr[2];
    hipEvent_t slot_done[2];
    int cur_slot;

    double* d_metrics;
    hipStream_t stream;
};

static inline int calc_head_len(int main_dim, int skip_dim, int use_film, int n_slots, int w2_dim, int shared_skip, int ord_pw) {
    if (main_dim == 16 && w2_dim == 0) {
        // Dedicated EndgameOrd16 1-layer head: w1_glob[3][16] + b1[16] + out[16] + skip[16] + bias[1] = 97
        return PN_GLOBALS * main_dim + main_dim * 3 + 1;
    }
    if (main_dim == 16) {
        // Dedicated EndgameOrd16-v2 2-layer C4-shared head (CReLU 64->W2 or Pairwise 32->W2) + 16ch shared linear skip
        int w2_in = ord_pw ? (4 * (main_dim / 2)) : (4 * main_dim);
        return PN_GLOBALS * main_dim + main_dim + w2_in * w2_dim + 2 * w2_dim + main_dim + 1;
    }
    int pw = main_dim / 2;
    int slot_pw = n_slots * pw;
    int skip_w_len = shared_skip ? main_dim : skip_dim;
    int off = n_slots * PN_GLOBALS * main_dim + n_slots * main_dim + (use_film ? n_slots * main_dim : 0);
    off += 4 * slot_pw * w2_dim + w2_dim + w2_dim + skip_w_len + 1;
    return off;
}

__device__ __forceinline__ uint32_t ord16_bucket_of(
    uint32_t phase, int n_buckets, int phase_start, int num_phases
) {
    if (n_buckets <= 1) return 0u;
    if (n_buckets == 2) return phase & 1u;
    uint32_t rel = (phase >= (uint32_t)phase_start) ? (phase - (uint32_t)phase_start) : 0u;
    uint32_t b = (rel * (uint32_t)n_buckets) / (uint32_t)num_phases;
    if (b >= (uint32_t)n_buckets) b = (uint32_t)(n_buckets - 1);
    return b;
}

__device__ __forceinline__ uint32_t pn_bucket_of(uint32_t phase, int n_buckets, int parity_buckets) {
    if (parity_buckets != 0) {
        uint32_t groups = (uint32_t)(n_buckets >> 1);
        uint32_t g = (phase * groups) / (uint32_t)PHASE_COUNT;
        if (g >= groups) g = groups - 1u;
        return g * 2u + (phase & 1u);
    }
    uint32_t b = (phase * (uint32_t)n_buckets) / (uint32_t)PHASE_COUNT;
    if (b >= (uint32_t)n_buckets) b = (uint32_t)(n_buckets - 1);
    return b;
}

__device__ __forceinline__ uint64_t pn_get_moves(uint64_t p, uint64_t o) {
    const uint64_t empty = ~(p | o);
    const uint64_t mh = o & 0x7e7e7e7e7e7e7e7eULL;
    uint64_t moves = 0ULL;
    { uint64_t f = mh & (p << 1); f |= mh & (f << 1); uint64_t pre = mh & (mh << 1); f |= pre & (f << 2); f |= pre & (f << 2); moves |= (f << 1);
      f = mh & (p >> 1); f |= mh & (f >> 1); pre = mh & (mh >> 1); f |= pre & (f >> 2); f |= pre & (f >> 2); moves |= (f >> 1); }
    { uint64_t f = o & (p << 8); f |= o & (f << 8); uint64_t pre = o & (o << 8); f |= pre & (f << 16); f |= pre & (f << 16); moves |= (f << 8);
      f = o & (p >> 8); f |= o & (f >> 8); pre = o & (o >> 8); f |= pre & (f >> 16); f |= pre & (f >> 16); moves |= (f >> 8); }
    { uint64_t f = mh & (p << 7); f |= mh & (f << 7); uint64_t pre = mh & (mh << 7); f |= pre & (f << 14); f |= pre & (f << 14); moves |= (f << 7);
      f = mh & (p >> 7); f |= mh & (f >> 7); pre = mh & (mh >> 7); f |= pre & (f >> 14); f |= pre & (f >> 14); moves |= (f >> 7); }
    { uint64_t f = mh & (p << 9); f |= mh & (f << 9); uint64_t pre = mh & (mh << 9); f |= pre & (f << 18); f |= pre & (f << 18); moves |= (f << 9);
      f = mh & (p >> 9); f |= mh & (f >> 9); pre = mh & (mh >> 9); f |= pre & (f >> 18); f |= pre & (f >> 18); moves |= (f >> 9); }
    return moves & empty;
}

__device__ __forceinline__ uint32_t pn_extract_feat(uint64_t p, uint64_t o, int pat, int rot) {
    int nsq = cp_pat_nsq[pat];
    uint32_t idx = 0;
    #pragma unroll
    for (int i = 0; i < MAX_PAT_SQ; ++i) {
        if (i < nsq) {
            uint8_t sq = cp_pat_coords[pat][rot][i];
            idx = idx * 3u + (uint32_t)(2 * ((p >> sq) & 1ULL) + ((o >> sq) & 1ULL));
        }
    }
    return cp_pat_offsets[pat] + idx;
}

__device__ __forceinline__ float pn_screlu(float x) {
    float c = fminf(fmaxf(x, 0.0f), 1.0f);
    return c * c;
}
__device__ __forceinline__ float pn_screlu_grad(float x, float u) {
    return (x > 0.0f && x < 1.0f) ? (u * (2.0f * x)) : (u * 0.01f);
}
__device__ __forceinline__ float pn_clip_grad(float x, float u) {
    return (x > 0.0f && x < 1.0f) ? u : (u * 0.01f);
}
__device__ __forceinline__ float pn_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

template<int MAIN_DIM, int SKIP_DIM, int B_WG, int USE_FILM, int N_SLOTS, int W2_DIM, int SHARED_SKIP>
__global__ void __launch_bounds__(B_WG * 32, 2) pure_nnue_fwd_bwd_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    int n_buckets,
    int parity_buckets,
    uint32_t weight_count,
    float huber_delta,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits,
    uint32_t* __restrict__ emb_seen,
    uint32_t* __restrict__ emb_touched,
    uint32_t* __restrict__ emb_touched_cnt,
    float* __restrict__ mob_grad,
    float* __restrict__ mob_g2,
    uint32_t* __restrict__ mob_hits,
    float* __restrict__ bias_grad,
    float* __restrict__ bias_g2,
    uint32_t* __restrict__ bias_hits
) {
    constexpr int STRIDE = MAIN_DIM + SKIP_DIM;
    constexpr int PW = MAIN_DIM / 2;
    constexpr int SLOT_PW = N_SLOTS * PW;
    constexpr int W2_IN = 4 * SLOT_PW;
    constexpr int OFF_B1 = N_SLOTS * PN_GLOBALS * MAIN_DIM;
    constexpr int OFF_GAMMA = OFF_B1 + N_SLOTS * MAIN_DIM;
    constexpr int OFF_W2 = OFF_GAMMA + (USE_FILM ? N_SLOTS * MAIN_DIM : 0);
    constexpr int OFF_B2 = OFF_W2 + W2_IN * W2_DIM;
    constexpr int OFF_OUT = OFF_B2 + W2_DIM;
    constexpr int OFF_SKIP_W = OFF_OUT + W2_DIM;
    constexpr int SKIP_W_LEN = SHARED_SKIP ? MAIN_DIM : SKIP_DIM;
    constexpr int OFF_BIAS = OFF_SKIP_W + SKIP_W_LEN;
    constexpr int HEAD_LEN = OFF_BIAS + 1;
    constexpr int WG_THREADS = B_WG * 32;
    constexpr bool USE_LDS_HGRAD = (HEAD_LEN <= 4608);

    const int gid = blockIdx.x / wgs_per_group;
    const int wg_local = blockIdx.x % wgs_per_group;
    if (gid >= num_groups) return;

    const GroupMeta gm = groups[gid];
    const uint32_t base_rec = (uint32_t)chunk_start + (uint32_t)(wg_local * B_WG);
    if (base_rec >= gm.count) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t phase = gm.phase;
    const uint32_t bucket = pn_bucket_of(phase, n_buckets, parity_buckets);
    const uint32_t bucket_off = bucket * weight_count;

    __shared__ float s_head[HEAD_LEN];
    __shared__ float s_hgrad[USE_LDS_HGRAD ? HEAD_LEN : 1];
    __shared__ uint32_t s_pat[B_WG][N_FEATURES];
    __shared__ float s_globals[B_WG][3];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_source[B_WG][W2_IN];
    __shared__ float s_d2[B_WG][PN_DIRS * W2_DIM];
    __shared__ float s_source_g[B_WG][W2_IN];
    __shared__ float s_skip_acc[B_WG][8];
    __shared__ float s_wg_stats[4];

    float* __restrict__ hg_dst = USE_LDS_HGRAD ? s_hgrad : (head_grad + (size_t)gid * HEAD_LEN);
    const float* __restrict__ g_head = heads + (size_t)phase * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
        s_head[i] = g_head[i];
        if constexpr (USE_LDS_HGRAD) s_hgrad[i] = 0.0f;
    }
    if (tid < 4) s_wg_stats[tid] = 0.0f;
    __syncthreads();

    const uint32_t rec_idx = base_rec + (uint32_t)wid;
    if (rec_idx < gm.count) {
        const RawRecord rec = records[gm.offset + rec_idx];
        const uint64_t p_bits = rec.player;
        const uint64_t o_bits = rec.opponent;
        const float target = (float)rec.value;

        // 1. Extract 56 features + 3 lightweight globals
        if (lane < 28) {
            int f0 = lane, f1 = lane + 28;
            s_pat[wid][f0] = pn_extract_feat(p_bits, o_bits, f0 >> 2, f0 & 3);
            s_pat[wid][f1] = pn_extract_feat(p_bits, o_bits, f1 >> 2, f1 & 3);
        }
        if (lane == 0) {
            uint32_t own_m = __popcll(pn_get_moves(p_bits, o_bits));
            uint32_t opp_m = __popcll(pn_get_moves(o_bits, p_bits));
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

        // 2. Separate skip (if SKIP_DIM==8) + mobility + bias prediction
        float skip_part = 0.0f;
        if constexpr (SKIP_DIM == 8 && SHARED_SKIP == 0) {
            if (lane < 8) {
                float sa = 0.0f;
                for (int f = 0; f < N_FEATURES; ++f) {
                    sa += emb[(size_t)(bucket_off + s_pat[wid][f]) * STRIDE + MAIN_DIM + lane];
                }
                s_skip_acc[wid][lane] = sa;
                skip_part = sa * s_head[OFF_SKIP_W + lane];
            }
        }
        if (lane == 8) {
            skip_part = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];
        }
        float add_pred = pn_wave32_sum(skip_part);

        // 3. L1 accumulate (1 or 2 spatial slots) + optional FiLM / shared skip + Pairwise CReLU
        const float g0 = s_globals[wid][0];
        const float g1 = s_globals[wid][1];
        const float g2 = s_globals[wid][2];

        constexpr int PASSES = (MAIN_DIM > 32) ? 2 : 1;
        float raw[N_SLOTS][PASSES][4];
        float pre[N_SLOTS][PASSES][4];
        float h[N_SLOTS][PASSES][4];
        float gamma_v[N_SLOTS][PASSES];
        float hp_fwd[N_SLOTS][4];
        float sh_acc[PASSES];
        float sh_skip_lane = 0.0f;

        #pragma unroll
        for (int slot = 0; slot < N_SLOTS; ++slot) {
            const int w1_base = slot * PN_GLOBALS * MAIN_DIM;
            const int b1_base = OFF_B1 + slot * MAIN_DIM;
            const int gm_base = OFF_GAMMA + slot * MAIN_DIM;
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                int ch = lane + p * 32;
                float bk = 0.0f;
                float gm_c = 1.0f;
                if (ch < MAIN_DIM) {
                    bk = s_head[b1_base + ch]
                        + g0 * s_head[w1_base + 0 * MAIN_DIM + ch]
                        + g1 * s_head[w1_base + 1 * MAIN_DIM + ch]
                        + g2 * s_head[w1_base + 2 * MAIN_DIM + ch];
                    if constexpr (USE_FILM == 1) gm_c = s_head[gm_base + ch];
                }
                gamma_v[slot][p] = gm_c;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (ch < MAIN_DIM) {
                    if constexpr (N_SLOTS == 1) {
                        #pragma unroll 1
                        for (int pat = 0; pat < N_PATTERNS; ++pat) {
                            a0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * STRIDE + ch];
                            a1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * STRIDE + ch];
                            a2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * STRIDE + ch];
                            a3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * STRIDE + ch];
                        }
                    } else {
                        #pragma unroll 1
                        for (int pi = 0; pi < 7; ++pi) {
                            int pat = PN_SLOT_PATS[slot][pi];
                            a0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * STRIDE + ch];
                            a1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * STRIDE + ch];
                            a2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * STRIDE + ch];
                            a3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * STRIDE + ch];
                        }
                    }
                }
                raw[slot][p][0] = a0; raw[slot][p][1] = a1; raw[slot][p][2] = a2; raw[slot][p][3] = a3;
                if constexpr (SHARED_SKIP == 1 && N_SLOTS == 1) {
                    float rsum = a0 + a1 + a2 + a3;
                    sh_acc[p] = rsum;
                    if (ch < MAIN_DIM) sh_skip_lane += rsum * s_head[OFF_SKIP_W + ch];
                }
                pre[slot][p][0] = a0 * gm_c + bk;
                pre[slot][p][1] = a1 * gm_c + bk;
                pre[slot][p][2] = a2 * gm_c + bk;
                pre[slot][p][3] = a3 * gm_c + bk;
                h[slot][p][0] = fminf(fmaxf(pre[slot][p][0], 0.0f), 1.0f);
                h[slot][p][1] = fminf(fmaxf(pre[slot][p][1], 0.0f), 1.0f);
                h[slot][p][2] = fminf(fmaxf(pre[slot][p][2], 0.0f), 1.0f);
                h[slot][p][3] = fminf(fmaxf(pre[slot][p][3], 0.0f), 1.0f);
            }

            if constexpr (MAIN_DIM <= 32) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    hp_fwd[slot][r] = __shfl(h[slot][0][r], (lane + PW) & 31, 32);
                    if (lane < PW) s_source[wid][r * SLOT_PW + slot * PW + lane] = h[slot][0][r] * hp_fwd[slot][r];
                }
            } else {
                constexpr int IN_LO = 32 - PW;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float a = __shfl(h[slot][0][r], (lane + PW) & 31, 32);
                    float b = __shfl(h[slot][1][r], (lane - IN_LO) & 31, 32);
                    hp_fwd[slot][r] = (lane < IN_LO) ? a : b;
                    if (lane < PW) s_source[wid][r * SLOT_PW + slot * PW + lane] = h[slot][0][r] * hp_fwd[slot][r];
                }
            }
        }
        if constexpr (SHARED_SKIP == 1 && N_SLOTS == 1) {
            add_pred += pn_wave32_sum(sh_skip_lane);
        }
        __builtin_amdgcn_wave_barrier();

        // 4. L2 + SCReLU + Output & 5. Error/Huber & 6. Backward L2
        float nn_out = 0.0f;
        float p2_v[4];
        float h2_v[4];
        if constexpr (W2_DIM == 16) {
            const int j = lane & 15;
            const int r_a = (lane >> 4) * 2;
            const int r_b = r_a + 1;
            const float b2_j = s_head[OFF_B2 + j];
            float p2_a = b2_j, p2_b = b2_j;
            for (int d = 0; d < 4; ++d) {
                const int src_base_a = ((d + r_a) & 3) * SLOT_PW;
                const int src_base_b = ((d + r_b) & 3) * SLOT_PW;
                const int w2_base = OFF_W2 + (d * SLOT_PW) * W2_DIM + j;
                #pragma unroll 4
                for (int s = 0; s < SLOT_PW; ++s) {
                    float w = s_head[w2_base + s * W2_DIM];
                    p2_a += s_source[wid][src_base_a + s] * w;
                    p2_b += s_source[wid][src_base_b + s] * w;
                }
            }
            p2_v[0] = p2_a; p2_v[1] = p2_b;
            h2_v[0] = pn_screlu(p2_a);
            h2_v[1] = pn_screlu(p2_b);
            nn_out = pn_wave32_sum((h2_v[0] + h2_v[1]) * s_head[OFF_OUT + j]) + s_head[OFF_BIAS];
        } else {
            const int j = lane;
            const float b2_j = s_head[OFF_B2 + j];
            p2_v[0] = b2_j; p2_v[1] = b2_j; p2_v[2] = b2_j; p2_v[3] = b2_j;
            for (int d = 0; d < 4; ++d) {
                const int sb0 = ((d + 0) & 3) * SLOT_PW;
                const int sb1 = ((d + 1) & 3) * SLOT_PW;
                const int sb2 = ((d + 2) & 3) * SLOT_PW;
                const int sb3 = ((d + 3) & 3) * SLOT_PW;
                const int w2_base = OFF_W2 + (d * SLOT_PW) * W2_DIM + j;
                #pragma unroll 4
                for (int s = 0; s < SLOT_PW; ++s) {
                    float w = s_head[w2_base + s * W2_DIM];
                    p2_v[0] += s_source[wid][sb0 + s] * w;
                    p2_v[1] += s_source[wid][sb1 + s] * w;
                    p2_v[2] += s_source[wid][sb2 + s] * w;
                    p2_v[3] += s_source[wid][sb3 + s] * w;
                }
            }
            float hsum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                h2_v[r] = pn_screlu(p2_v[r]);
                hsum += h2_v[r];
            }
            nn_out = pn_wave32_sum(hsum * s_head[OFF_OUT + j]) + s_head[OFF_BIAS];
        }

        const float pred = add_pred + nn_out;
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
            atomicAdd(&hg_dst[OFF_BIAS], grad);
        }
        float skip_g_val = 0.0f;
        if constexpr (SKIP_DIM == 8) {
            if (lane < 8) {
                atomicAdd(&hg_dst[OFF_SKIP_W + lane], grad * s_skip_acc[wid][lane]);
                skip_g_val = grad * s_head[OFF_SKIP_W + lane];
            }
        }

        if constexpr (W2_DIM == 16) {
            const int j = lane & 15;
            const int r_a = (lane >> 4) * 2;
            const int r_b = r_a + 1;
            const float out_w_j = s_head[OFF_OUT + j];
            const float d2_a = pn_screlu_grad(p2_v[0], grad * out_w_j);
            const float d2_b = pn_screlu_grad(p2_v[1], grad * out_w_j);
            s_d2[wid][r_a * W2_DIM + j] = d2_a;
            s_d2[wid][r_b * W2_DIM + j] = d2_b;

            float g_out_sum = grad * (h2_v[0] + h2_v[1]);
            g_out_sum += __shfl_xor(g_out_sum, 16, 32);
            float g_b2_sum = d2_a + d2_b;
            g_b2_sum += __shfl_xor(g_b2_sum, 16, 32);
            if (lane < W2_DIM) {
                atomicAdd(&hg_dst[OFF_OUT + j], g_out_sum);
                atomicAdd(&hg_dst[OFF_B2 + j], g_b2_sum);
            }
            for (int d = 0; d < 4; ++d) {
                const int src_base_a = ((d + r_a) & 3) * SLOT_PW;
                const int src_base_b = ((d + r_b) & 3) * SLOT_PW;
                const int w2_base = OFF_W2 + (d * SLOT_PW) * W2_DIM + j;
                #pragma unroll 4
                for (int s = 0; s < SLOT_PW; ++s) {
                    float gw = d2_a * s_source[wid][src_base_a + s] + d2_b * s_source[wid][src_base_b + s];
                    gw += __shfl_xor(gw, 16, 32);
                    if (lane < W2_DIM) {
                        atomicAdd(&hg_dst[w2_base + s * W2_DIM], gw);
                    }
                }
            }
        } else {
            const int j = lane;
            const float out_w_j = s_head[OFF_OUT + j];
            float d2_v[4];
            float g_out_sum = 0.0f;
            float g_b2_sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                d2_v[r] = pn_screlu_grad(p2_v[r], grad * out_w_j);
                s_d2[wid][r * W2_DIM + j] = d2_v[r];
                g_out_sum += grad * h2_v[r];
                g_b2_sum += d2_v[r];
            }
            atomicAdd(&hg_dst[OFF_OUT + j], g_out_sum);
            atomicAdd(&hg_dst[OFF_B2 + j], g_b2_sum);
            for (int d = 0; d < 4; ++d) {
                const int sb0 = ((d + 0) & 3) * SLOT_PW;
                const int sb1 = ((d + 1) & 3) * SLOT_PW;
                const int sb2 = ((d + 2) & 3) * SLOT_PW;
                const int sb3 = ((d + 3) & 3) * SLOT_PW;
                const int w2_base = OFF_W2 + (d * SLOT_PW) * W2_DIM + j;
                #pragma unroll 4
                for (int s = 0; s < SLOT_PW; ++s) {
                    float gw = d2_v[0] * s_source[wid][sb0 + s]
                             + d2_v[1] * s_source[wid][sb1 + s]
                             + d2_v[2] * s_source[wid][sb2 + s]
                             + d2_v[3] * s_source[wid][sb3 + s];
                    atomicAdd(&hg_dst[w2_base + s * W2_DIM], gw);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // source_g from LDS s_head & s_d2
        for (int src_idx = lane; src_idx < W2_IN; src_idx += 32) {
            int sr = src_idx / SLOT_PW;
            int ss = src_idx % SLOT_PW;
            float sg = 0.0f;
            for (int r = 0; r < 4; ++r) {
                int d = (sr - r) & 3;
                int k = d * SLOT_PW + ss;
                const float* w2_row = s_head + OFF_W2 + k * W2_DIM;
                const float* d2_row = &s_d2[wid][r * W2_DIM];
                #pragma unroll 8
                for (int jj = 0; jj < W2_DIM; ++jj) {
                    sg += d2_row[jj] * w2_row[jj];
                }
            }
            s_source_g[wid][src_idx] = sg;
        }
        __builtin_amdgcn_wave_barrier();

        // 7. Backward through Pairwise + FiLM -> hg_dst + per-slot embedding gradients
        float d_emb[N_SLOTS][PASSES][4];
        #pragma unroll
        for (int slot = 0; slot < N_SLOTS; ++slot) {
            const int w1_base = slot * PN_GLOBALS * MAIN_DIM;
            const int b1_base = OFF_B1 + slot * MAIN_DIM;
            const int gm_base = OFF_GAMMA + slot * MAIN_DIM;
            if constexpr (MAIN_DIM <= 32) {
                float ds = 0.0f;
                float dg = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float h_lo = __shfl(h[slot][0][r], (lane - PW) & 31, 32);
                    float din = 0.0f;
                    if (lane < PW) {
                        din = pn_clip_grad(pre[slot][0][r], s_source_g[wid][r * SLOT_PW + slot * PW + lane] * hp_fwd[slot][r]);
                    } else if (lane < MAIN_DIM) {
                        din = pn_clip_grad(pre[slot][0][r], s_source_g[wid][r * SLOT_PW + slot * PW + (lane - PW)] * h_lo);
                    }
                    d_emb[slot][0][r] = din * gamma_v[slot][0];
                    ds += din;
                    dg += din * raw[slot][0][r];
                }
                if (lane < MAIN_DIM) {
                    atomicAdd(&hg_dst[b1_base + lane], ds);
                    atomicAdd(&hg_dst[w1_base + 0 * MAIN_DIM + lane], ds * g0);
                    atomicAdd(&hg_dst[w1_base + 1 * MAIN_DIM + lane], ds * g1);
                    atomicAdd(&hg_dst[w1_base + 2 * MAIN_DIM + lane], ds * g2);
                    if constexpr (USE_FILM == 1) atomicAdd(&hg_dst[gm_base + lane], dg);
                }
            } else {
                constexpr int IN_LO = 32 - PW;
                float ds0 = 0.0f, ds1 = 0.0f;
                float dg0 = 0.0f, dg1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float h0_lo = __shfl(h[slot][0][r], (lane - PW) & 31, 32);
                    float h1_lo = __shfl(h[slot][0][r], (lane + IN_LO) & 31, 32);
                    float din0 = 0.0f;
                    if (lane < PW) {
                        din0 = pn_clip_grad(pre[slot][0][r], s_source_g[wid][r * SLOT_PW + slot * PW + lane] * hp_fwd[slot][r]);
                    } else {
                        din0 = pn_clip_grad(pre[slot][0][r], s_source_g[wid][r * SLOT_PW + slot * PW + (lane - PW)] * h0_lo);
                    }
                    ds0 += din0;
                    dg0 += din0 * raw[slot][0][r];
                    d_emb[slot][0][r] = din0 * gamma_v[slot][0];

                    float din1 = 0.0f;
                    if (lane + 32 < MAIN_DIM) {
                        din1 = pn_clip_grad(pre[slot][1][r], s_source_g[wid][r * SLOT_PW + slot * PW + (lane + IN_LO)] * h1_lo);
                    }
                    ds1 += din1;
                    dg1 += din1 * raw[slot][1][r];
                    d_emb[slot][1][r] = din1 * gamma_v[slot][1];
                }
                atomicAdd(&hg_dst[b1_base + lane], ds0);
                atomicAdd(&hg_dst[w1_base + 0 * MAIN_DIM + lane], ds0 * g0);
                atomicAdd(&hg_dst[w1_base + 1 * MAIN_DIM + lane], ds0 * g1);
                atomicAdd(&hg_dst[w1_base + 2 * MAIN_DIM + lane], ds0 * g2);
                if constexpr (USE_FILM == 1) atomicAdd(&hg_dst[gm_base + lane], dg0);
                if (lane + 32 < MAIN_DIM) {
                    int ch1 = lane + 32;
                    atomicAdd(&hg_dst[b1_base + ch1], ds1);
                    atomicAdd(&hg_dst[w1_base + 0 * MAIN_DIM + ch1], ds1 * g0);
                    atomicAdd(&hg_dst[w1_base + 1 * MAIN_DIM + ch1], ds1 * g1);
                    atomicAdd(&hg_dst[w1_base + 2 * MAIN_DIM + ch1], ds1 * g2);
                    if constexpr (USE_FILM == 1) atomicAdd(&hg_dst[gm_base + ch1], dg1);
                }
            }
        }

        // 7b. Add shared skip gradients directly into skip_w and d_emb!
        if constexpr (SHARED_SKIP == 1 && N_SLOTS == 1) {
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                int ch = lane + p * 32;
                if (ch < MAIN_DIM) {
                    atomicAdd(&hg_dst[OFF_SKIP_W + ch], grad * sh_acc[p]);
                    float d_sh = grad * s_head[OFF_SKIP_W + ch];
                    d_emb[0][p][0] += d_sh;
                    d_emb[0][p][1] += d_sh;
                    d_emb[0][p][2] += d_sh;
                    d_emb[0][p][3] += d_sh;
                }
            }
        }

        // 8. Sparse Embedding gradient scatter (coalesced Wave32 atomics, deduplicated across 4 rots)
        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            const int slot = (N_SLOTS == 1) ? 0 : PN_PAT_SLOT[pat];
            uint32_t idxs[4] = {
                s_pat[wid][pat * 4 + 0],
                s_pat[wid][pat * 4 + 1],
                s_pat[wid][pat * 4 + 2],
                s_pat[wid][pat * 4 + 3]
            };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t idx = idxs[r];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idx) dup = true;
                if (dup) continue;
                uint32_t cnt = 1u;
                float g_p0 = d_emb[slot][0][r];
                float g_p1 = (PASSES == 2) ? d_emb[slot][PASSES - 1][r] : 0.0f;
                for (int nxt = r + 1; nxt < 4; ++nxt) {
                    if (idxs[nxt] == idx) {
                        cnt += 1u;
                        g_p0 += d_emb[slot][0][nxt];
                        if constexpr (PASSES == 2) g_p1 += d_emb[slot][1][nxt];
                    }
                }
                uint32_t state = bucket_off + idx;
                size_t base = (size_t)state * STRIDE;
                if (lane < MAIN_DIM) atomicAdd(&emb_grad[base + lane], g_p0);
                if constexpr (PASSES == 2) {
                    if (lane + 32 < MAIN_DIM) atomicAdd(&emb_grad[base + lane + 32], g_p1);
                }
                if constexpr (SKIP_DIM == 8) {
                    if (lane < 8) atomicAdd(&emb_grad[base + MAIN_DIM + lane], skip_g_val * (float)cnt);
                }
                if (lane == 0) {
                    if (emb_seen[state] < 1000000000u) atomicAdd(&emb_seen[state], cnt);
                    if (atomicAdd(&emb_hits[state], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = state;
                    }
                }
            }
        }

        // 9. Mobility + bias gradients
        if (lane == 0) {
            uint32_t mslot = phase * MOB_COUNT + s_mob[wid];
            atomicAdd(&mob_grad[mslot], grad);
            atomicAdd(&mob_g2[mslot], grad * grad);
            atomicAdd(&mob_hits[mslot], 1u);
        } else if (lane == 1) {
            atomicAdd(&bias_grad[phase], grad);
            atomicAdd(&bias_g2[phase], grad * grad);
            atomicAdd(&bias_hits[phase], 1u);
        }
    }

    // Flush LDS s_hgrad & s_wg_stats ONCE per WG
    __syncthreads();
    if constexpr (USE_LDS_HGRAD) {
        float* __restrict__ hgrad = head_grad + (size_t)gid * HEAD_LEN;
        for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
            float v = s_hgrad[i];
            if (v != 0.0f) atomicAdd(&hgrad[i], v);
        }
    }
    if (tid < 4) {
        atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
    }
}

// Dedicated EndgameOrd16 1-layer NN kernel (1 or 2 parity buckets, 16ch SCReLU + 16ch shared skip, frozen mob+bias)
template<int B_WG>
__global__ void __launch_bounds__(B_WG * 32, 4) ord16_fwd_bwd_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    int n_buckets,
    int ord_phase_start,
    int ord_num_phases,
    uint32_t weight_count,
    float huber_delta,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits,
    uint32_t* __restrict__ emb_seen,
    uint32_t* __restrict__ emb_touched,
    uint32_t* __restrict__ emb_touched_cnt
) {
    constexpr int DIM = 16;
    constexpr int OFF_B1 = PN_GLOBALS * DIM;   // 48
    constexpr int OFF_OUT = OFF_B1 + DIM;      // 64
    constexpr int OFF_SKIP = OFF_OUT + DIM;    // 80
    constexpr int OFF_BIAS = OFF_SKIP + DIM;   // 96
    constexpr int HEAD_LEN = OFF_BIAS + 1;     // 97
    constexpr int WG_THREADS = B_WG * 32;

    const int gid = blockIdx.x / wgs_per_group;
    const int wg_local = blockIdx.x % wgs_per_group;
    if (gid >= num_groups) return;

    const GroupMeta gm = groups[gid];
    const uint32_t base_rec = (uint32_t)chunk_start + (uint32_t)(wg_local * B_WG);
    if (base_rec >= gm.count) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t phase = gm.phase;
    const uint32_t bucket = ord16_bucket_of(phase, n_buckets, ord_phase_start, ord_num_phases);
    const uint32_t bucket_off = bucket * weight_count;

    __shared__ float s_head[HEAD_LEN];
    __shared__ float s_hgrad[HEAD_LEN];
    __shared__ uint32_t s_pat[B_WG][N_FEATURES];
    __shared__ float s_globals[B_WG][3];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_wg_stats[4];

    const float* __restrict__ g_head = heads + (size_t)phase * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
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

        if (lane < 28) {
            int f0 = lane, f1 = lane + 28;
            s_pat[wid][f0] = pn_extract_feat(p_bits, o_bits, f0 >> 2, f0 & 3);
            s_pat[wid][f1] = pn_extract_feat(p_bits, o_bits, f1 >> 2, f1 & 3);
        }
        if (lane == 0) {
            uint32_t own_m = __popcll(pn_get_moves(p_bits, o_bits));
            uint32_t opp_m = __popcll(pn_get_moves(o_bits, p_bits));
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

        const float g0 = s_globals[wid][0];
        const float g1 = s_globals[wid][1];
        const float g2 = s_globals[wid][2];
        const float base_pred = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
        float a_sum = 0.0f, h_sum = 0.0f;
        float lane_out = 0.0f;
        if (lane < DIM) {
            float bk = s_head[OFF_B1 + lane]
                + g0 * s_head[0 * DIM + lane]
                + g1 * s_head[1 * DIM + lane]
                + g2 * s_head[2 * DIM + lane];
            #pragma unroll 1
            for (int pat = 0; pat < N_PATTERNS; ++pat) {
                a0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * DIM + lane];
                a1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * DIM + lane];
                a2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * DIM + lane];
                a3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * DIM + lane];
            }
            a_sum = a0 + a1 + a2 + a3;
            pre0 = a0 + bk; pre1 = a1 + bk; pre2 = a2 + bk; pre3 = a3 + bk;
            h_sum = pn_screlu(pre0) + pn_screlu(pre1) + pn_screlu(pre2) + pn_screlu(pre3);
            lane_out = h_sum * s_head[OFF_OUT + lane] + a_sum * s_head[OFF_SKIP + lane];
        }
        const float nn_out = pn_wave32_sum(lane_out) + s_head[OFF_BIAS];
        const float pred = base_pred + nn_out;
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

        float d_emb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < DIM) {
            atomicAdd(&s_hgrad[OFF_OUT + lane], grad * h_sum);
            atomicAdd(&s_hgrad[OFF_SKIP + lane], grad * a_sum);
            float d_out = grad * s_head[OFF_OUT + lane];
            float d_sk = grad * s_head[OFF_SKIP + lane];
            float din0 = pn_screlu_grad(pre0, d_out);
            float din1 = pn_screlu_grad(pre1, d_out);
            float din2 = pn_screlu_grad(pre2, d_out);
            float din3 = pn_screlu_grad(pre3, d_out);
            float ds = din0 + din1 + din2 + din3;
            atomicAdd(&s_hgrad[OFF_B1 + lane], ds);
            atomicAdd(&s_hgrad[0 * DIM + lane], ds * g0);
            atomicAdd(&s_hgrad[1 * DIM + lane], ds * g1);
            atomicAdd(&s_hgrad[2 * DIM + lane], ds * g2);
            d_emb[0] = din0 + d_sk;
            d_emb[1] = din1 + d_sk;
            d_emb[2] = din2 + d_sk;
            d_emb[3] = din3 + d_sk;
        }

        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            uint32_t idxs[4] = {
                s_pat[wid][pat * 4 + 0],
                s_pat[wid][pat * 4 + 1],
                s_pat[wid][pat * 4 + 2],
                s_pat[wid][pat * 4 + 3]
            };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t idx = idxs[r];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idx) dup = true;
                if (dup) continue;
                uint32_t cnt = 1u;
                float g_val = d_emb[r];
                for (int nxt = r + 1; nxt < 4; ++nxt) {
                    if (idxs[nxt] == idx) {
                        cnt += 1u;
                        g_val += d_emb[nxt];
                    }
                }
                uint32_t state = bucket_off + idx;
                size_t base = (size_t)state * DIM;
                if (lane < DIM) atomicAdd(&emb_grad[base + lane], g_val);
                if (lane == 0) {
                    if (emb_seen[state] < 1000000000u) atomicAdd(&emb_seen[state], cnt);
                    if (atomicAdd(&emb_hits[state], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = state;
                    }
                }
            }
        }
    }

    __syncthreads();
    float* __restrict__ hgrad = head_grad + (size_t)gid * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
        float v = s_hgrad[i];
        if (v != 0.0f) atomicAdd(&hgrad[i], v);
    }
    if (tid < 4) {
        atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
    }
}

// Dedicated EndgameOrd16-v2 2-layer C4-shared NN kernel:
// 16ch CReLU (NO pairwise) -> C4-shared W2 (64 -> W2_DIM) -> SCReLU -> out + 16ch shared linear skip.
template<int W2_DIM, int B_WG>
__global__ void __launch_bounds__(B_WG * 32, 4) ord16_v2_fwd_bwd_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    int n_buckets,
    int ord_phase_start,
    int ord_num_phases,
    uint32_t weight_count,
    float huber_delta,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits,
    uint32_t* __restrict__ emb_seen,
    uint32_t* __restrict__ emb_touched,
    uint32_t* __restrict__ emb_touched_cnt
) {
    constexpr int DIM = 16;
    constexpr int W2_IN = 4 * DIM;                     // 64
    constexpr int OFF_B1 = PN_GLOBALS * DIM;           // 48
    constexpr int OFF_W2 = OFF_B1 + DIM;               // 64
    constexpr int OFF_B2 = OFF_W2 + W2_IN * W2_DIM;    // 576 (w2=8) / 1088 (w2=16)
    constexpr int OFF_OUT = OFF_B2 + W2_DIM;
    constexpr int OFF_SKIP = OFF_OUT + W2_DIM;
    constexpr int OFF_BIAS = OFF_SKIP + DIM;
    constexpr int HEAD_LEN = OFF_BIAS + 1;
    constexpr int WG_THREADS = B_WG * 32;

    const int gid = blockIdx.x / wgs_per_group;
    const int wg_local = blockIdx.x % wgs_per_group;
    if (gid >= num_groups) return;

    const GroupMeta gm = groups[gid];
    const uint32_t base_rec = (uint32_t)chunk_start + (uint32_t)(wg_local * B_WG);
    if (base_rec >= gm.count) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t phase = gm.phase;
    const uint32_t bucket = ord16_bucket_of(phase, n_buckets, ord_phase_start, ord_num_phases);
    const uint32_t bucket_off = bucket * weight_count;

    __shared__ float s_head[HEAD_LEN];
    __shared__ float s_hgrad[HEAD_LEN];
    __shared__ uint32_t s_pat[B_WG][N_FEATURES];
    __shared__ float s_globals[B_WG][3];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_c[B_WG][4][DIM];
    __shared__ float s_dp2[B_WG][4][W2_DIM];
    __shared__ float s_wg_stats[4];

    const float* __restrict__ g_head = heads + (size_t)phase * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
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

        if (lane < 28) {
            int f0 = lane, f1 = lane + 28;
            s_pat[wid][f0] = pn_extract_feat(p_bits, o_bits, f0 >> 2, f0 & 3);
            s_pat[wid][f1] = pn_extract_feat(p_bits, o_bits, f1 >> 2, f1 & 3);
        }
        if (lane == 0) {
            uint32_t own_m = __popcll(pn_get_moves(p_bits, o_bits));
            uint32_t opp_m = __popcll(pn_get_moves(o_bits, p_bits));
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

        const float g0 = s_globals[wid][0];
        const float g1 = s_globals[wid][1];
        const float g2 = s_globals[wid][2];
        const float base_pred = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];

        float pre[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a_sum = 0.0f;
        float skip_lane = 0.0f;
        if (lane < DIM) {
            float bk = s_head[OFF_B1 + lane]
                + g0 * s_head[0 * DIM + lane]
                + g1 * s_head[1 * DIM + lane]
                + g2 * s_head[2 * DIM + lane];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 1
            for (int pat = 0; pat < N_PATTERNS; ++pat) {
                a0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * DIM + lane];
                a1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * DIM + lane];
                a2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * DIM + lane];
                a3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * DIM + lane];
            }
            a_sum = a0 + a1 + a2 + a3;
            skip_lane = a_sum * s_head[OFF_SKIP + lane];
            pre[0] = a0 + bk; pre[1] = a1 + bk; pre[2] = a2 + bk; pre[3] = a3 + bk;
            s_c[wid][0][lane] = fminf(fmaxf(pre[0], 0.0f), 1.0f);
            s_c[wid][1][lane] = fminf(fmaxf(pre[1], 0.0f), 1.0f);
            s_c[wid][2][lane] = fminf(fmaxf(pre[2], 0.0f), 1.0f);
            s_c[wid][3][lane] = fminf(fmaxf(pre[3], 0.0f), 1.0f);
        }
        __builtin_amdgcn_wave_barrier();

        // Layer 2: C4-shared 64 -> W2_DIM + SCReLU
        float p2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h2_sum = 0.0f;
        float l2_lane = 0.0f;
        if (lane < W2_DIM) {
            float b2 = s_head[OFF_B2 + lane];
            p2[0] = b2; p2[1] = b2; p2[2] = b2; p2[3] = b2;
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    float w = s_head[OFF_W2 + (d * DIM + k) * W2_DIM + lane];
                    p2[0] += s_c[wid][(d + 0) & 3][k] * w;
                    p2[1] += s_c[wid][(d + 1) & 3][k] * w;
                    p2[2] += s_c[wid][(d + 2) & 3][k] * w;
                    p2[3] += s_c[wid][(d + 3) & 3][k] * w;
                }
            }
            h2_sum = pn_screlu(p2[0]) + pn_screlu(p2[1]) + pn_screlu(p2[2]) + pn_screlu(p2[3]);
            l2_lane = h2_sum * s_head[OFF_OUT + lane];
        }
        const float nn_out = pn_wave32_sum(l2_lane + skip_lane) + s_head[OFF_BIAS];
        const float pred = base_pred + nn_out;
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

        // Backward L2
        if (lane < W2_DIM) {
            atomicAdd(&s_hgrad[OFF_OUT + lane], grad * h2_sum);
            float d_out = grad * s_head[OFF_OUT + lane];
            float dp0 = pn_screlu_grad(p2[0], d_out);
            float dp1 = pn_screlu_grad(p2[1], d_out);
            float dp2 = pn_screlu_grad(p2[2], d_out);
            float dp3 = pn_screlu_grad(p2[3], d_out);
            s_dp2[wid][0][lane] = dp0;
            s_dp2[wid][1][lane] = dp1;
            s_dp2[wid][2][lane] = dp2;
            s_dp2[wid][3][lane] = dp3;
            atomicAdd(&s_hgrad[OFF_B2 + lane], dp0 + dp1 + dp2 + dp3);
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    float dw = s_c[wid][(d + 0) & 3][k] * dp0
                             + s_c[wid][(d + 1) & 3][k] * dp1
                             + s_c[wid][(d + 2) & 3][k] * dp2
                             + s_c[wid][(d + 3) & 3][k] * dp3;
                    atomicAdd(&s_hgrad[OFF_W2 + (d * DIM + k) * W2_DIM + lane], dw);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // Backward L1 + shared skip
        float d_emb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < DIM) {
            atomicAdd(&s_hgrad[OFF_SKIP + lane], grad * a_sum);
            float d_sk = grad * s_head[OFF_SKIP + lane];
            float dc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int j = 0; j < W2_DIM; ++j) {
                    float w = s_head[OFF_W2 + (d * DIM + lane) * W2_DIM + j];
                    dc[0] += s_dp2[wid][(0 + 4 - d) & 3][j] * w;
                    dc[1] += s_dp2[wid][(1 + 4 - d) & 3][j] * w;
                    dc[2] += s_dp2[wid][(2 + 4 - d) & 3][j] * w;
                    dc[3] += s_dp2[wid][(3 + 4 - d) & 3][j] * w;
                }
            }
            float ds = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float din = (pre[r] > 0.0f && pre[r] < 1.0f) ? dc[r] : 0.0f;
                ds += din;
                d_emb[r] = din + d_sk;
            }
            atomicAdd(&s_hgrad[OFF_B1 + lane], ds);
            atomicAdd(&s_hgrad[0 * DIM + lane], ds * g0);
            atomicAdd(&s_hgrad[1 * DIM + lane], ds * g1);
            atomicAdd(&s_hgrad[2 * DIM + lane], ds * g2);
        }

        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            uint32_t idxs[4] = {
                s_pat[wid][pat * 4 + 0],
                s_pat[wid][pat * 4 + 1],
                s_pat[wid][pat * 4 + 2],
                s_pat[wid][pat * 4 + 3]
            };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t idx = idxs[r];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idx) dup = true;
                if (dup) continue;
                uint32_t cnt = 1u;
                float g_val = d_emb[r];
                for (int nxt = r + 1; nxt < 4; ++nxt) {
                    if (idxs[nxt] == idx) {
                        cnt += 1u;
                        g_val += d_emb[nxt];
                    }
                }
                uint32_t state = bucket_off + idx;
                size_t base = (size_t)state * DIM;
                if (lane < DIM) atomicAdd(&emb_grad[base + lane], g_val);
                if (lane == 0) {
                    if (emb_seen[state] < 1000000000u) atomicAdd(&emb_seen[state], cnt);
                    if (atomicAdd(&emb_hits[state], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = state;
                    }
                }
            }
        }
    }

    __syncthreads();
    float* __restrict__ hgrad = head_grad + (size_t)gid * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
        float v = s_hgrad[i];
        if (v != 0.0f) atomicAdd(&hgrad[i], v);
    }
    if (tid < 4) {
        atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
    }
}

// Dedicated EndgameOrd16-PW 2-layer Pairwise C4-shared NN kernel:
// 16ch CReLU -> Pairwise (16 -> 8) -> C4-shared W2 (32 -> W2_DIM) -> SCReLU -> out + 16ch shared linear skip.
template<int W2_DIM, int B_WG>
__global__ void __launch_bounds__(B_WG * 32, 4) ord16_pw_fwd_bwd_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    int n_buckets,
    int ord_phase_start,
    int ord_num_phases,
    uint32_t weight_count,
    float huber_delta,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    float* __restrict__ emb_grad,
    uint32_t* __restrict__ emb_hits,
    uint32_t* __restrict__ emb_seen,
    uint32_t* __restrict__ emb_touched,
    uint32_t* __restrict__ emb_touched_cnt
) {
    constexpr int DIM = 16;
    constexpr int PW = 8;
    constexpr int W2_IN = 4 * PW;                      // 32
    constexpr int OFF_B1 = PN_GLOBALS * DIM;           // 48
    constexpr int OFF_W2 = OFF_B1 + DIM;               // 64
    constexpr int OFF_B2 = OFF_W2 + W2_IN * W2_DIM;    // 320 / 576 / 1088
    constexpr int OFF_OUT = OFF_B2 + W2_DIM;
    constexpr int OFF_SKIP = OFF_OUT + W2_DIM;
    constexpr int OFF_BIAS = OFF_SKIP + DIM;
    constexpr int HEAD_LEN = OFF_BIAS + 1;
    constexpr int WG_THREADS = B_WG * 32;

    const int gid = blockIdx.x / wgs_per_group;
    const int wg_local = blockIdx.x % wgs_per_group;
    if (gid >= num_groups) return;

    const GroupMeta gm = groups[gid];
    const uint32_t base_rec = (uint32_t)chunk_start + (uint32_t)(wg_local * B_WG);
    if (base_rec >= gm.count) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t phase = gm.phase;
    const uint32_t bucket = ord16_bucket_of(phase, n_buckets, ord_phase_start, ord_num_phases);
    const uint32_t bucket_off = bucket * weight_count;

    __shared__ float s_head[HEAD_LEN];
    __shared__ float s_hgrad[HEAD_LEN];
    __shared__ uint32_t s_pat[B_WG][N_FEATURES];
    __shared__ float s_globals[B_WG][3];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_pw[B_WG][4][PW];
    __shared__ float s_dp2[B_WG][4][W2_DIM];
    __shared__ float s_wg_stats[4];

    const float* __restrict__ g_head = heads + (size_t)phase * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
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

        if (lane < 28) {
            int f0 = lane, f1 = lane + 28;
            s_pat[wid][f0] = pn_extract_feat(p_bits, o_bits, f0 >> 2, f0 & 3);
            s_pat[wid][f1] = pn_extract_feat(p_bits, o_bits, f1 >> 2, f1 & 3);
        }
        if (lane == 0) {
            uint32_t own_m = __popcll(pn_get_moves(p_bits, o_bits));
            uint32_t opp_m = __popcll(pn_get_moves(o_bits, p_bits));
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

        const float g0 = s_globals[wid][0];
        const float g1 = s_globals[wid][1];
        const float g2 = s_globals[wid][2];
        const float base_pred = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];

        float pre[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a_sum = 0.0f;
        float skip_lane = 0.0f;
        if (lane < DIM) {
            float bk = s_head[OFF_B1 + lane]
                + g0 * s_head[0 * DIM + lane]
                + g1 * s_head[1 * DIM + lane]
                + g2 * s_head[2 * DIM + lane];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 1
            for (int pat = 0; pat < N_PATTERNS; ++pat) {
                a0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * DIM + lane];
                a1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * DIM + lane];
                a2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * DIM + lane];
                a3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * DIM + lane];
            }
            a_sum = a0 + a1 + a2 + a3;
            skip_lane = a_sum * s_head[OFF_SKIP + lane];
            pre[0] = a0 + bk; pre[1] = a1 + bk; pre[2] = a2 + bk; pre[3] = a3 + bk;
            c[0] = fminf(fmaxf(pre[0], 0.0f), 1.0f);
            c[1] = fminf(fmaxf(pre[1], 0.0f), 1.0f);
            c[2] = fminf(fmaxf(pre[2], 0.0f), 1.0f);
            c[3] = fminf(fmaxf(pre[3], 0.0f), 1.0f);
        }
        float c_partner[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            c_partner[r] = __shfl(c[r], (lane ^ 8) & 15, 32);
            if (lane < PW) s_pw[wid][r][lane] = c[r] * c_partner[r];
        }
        __builtin_amdgcn_wave_barrier();

        // Layer 2: C4-shared 32 -> W2_DIM + SCReLU
        float p2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h2_sum = 0.0f;
        float l2_lane = 0.0f;
        if (lane < W2_DIM) {
            float b2 = s_head[OFF_B2 + lane];
            p2[0] = b2; p2[1] = b2; p2[2] = b2; p2[3] = b2;
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int k = 0; k < PW; ++k) {
                    float w = s_head[OFF_W2 + (d * PW + k) * W2_DIM + lane];
                    p2[0] += s_pw[wid][(d + 0) & 3][k] * w;
                    p2[1] += s_pw[wid][(d + 1) & 3][k] * w;
                    p2[2] += s_pw[wid][(d + 2) & 3][k] * w;
                    p2[3] += s_pw[wid][(d + 3) & 3][k] * w;
                }
            }
            h2_sum = pn_screlu(p2[0]) + pn_screlu(p2[1]) + pn_screlu(p2[2]) + pn_screlu(p2[3]);
            l2_lane = h2_sum * s_head[OFF_OUT + lane];
        }
        const float nn_out = pn_wave32_sum(l2_lane + skip_lane) + s_head[OFF_BIAS];
        const float pred = base_pred + nn_out;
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

        // Backward L2
        if (lane < W2_DIM) {
            atomicAdd(&s_hgrad[OFF_OUT + lane], grad * h2_sum);
            float d_out = grad * s_head[OFF_OUT + lane];
            float dp0 = pn_screlu_grad(p2[0], d_out);
            float dp1 = pn_screlu_grad(p2[1], d_out);
            float dp2 = pn_screlu_grad(p2[2], d_out);
            float dp3 = pn_screlu_grad(p2[3], d_out);
            s_dp2[wid][0][lane] = dp0;
            s_dp2[wid][1][lane] = dp1;
            s_dp2[wid][2][lane] = dp2;
            s_dp2[wid][3][lane] = dp3;
            atomicAdd(&s_hgrad[OFF_B2 + lane], dp0 + dp1 + dp2 + dp3);
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int k = 0; k < PW; ++k) {
                    float dw = s_pw[wid][(d + 0) & 3][k] * dp0
                             + s_pw[wid][(d + 1) & 3][k] * dp1
                             + s_pw[wid][(d + 2) & 3][k] * dp2
                             + s_pw[wid][(d + 3) & 3][k] * dp3;
                    atomicAdd(&s_hgrad[OFF_W2 + (d * PW + k) * W2_DIM + lane], dw);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // Backward L1 (Pairwise) + shared skip
        float dpw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < PW) {
            #pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int j = 0; j < W2_DIM; ++j) {
                    float w = s_head[OFF_W2 + (d * PW + lane) * W2_DIM + j];
                    dpw[0] += s_dp2[wid][(0 + 4 - d) & 3][j] * w;
                    dpw[1] += s_dp2[wid][(1 + 4 - d) & 3][j] * w;
                    dpw[2] += s_dp2[wid][(2 + 4 - d) & 3][j] * w;
                    dpw[3] += s_dp2[wid][(3 + 4 - d) & 3][j] * w;
                }
            }
        }
        float dpw_s[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            dpw_s[r] = __shfl(dpw[r], lane & 7, 32);
        }

        float d_emb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < DIM) {
            atomicAdd(&s_hgrad[OFF_SKIP + lane], grad * a_sum);
            float d_sk = grad * s_head[OFF_SKIP + lane];
            float ds = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dc = dpw_s[r] * c_partner[r];
                float din = (pre[r] > 0.0f && pre[r] < 1.0f) ? dc : 0.0f;
                ds += din;
                d_emb[r] = din + d_sk;
            }
            atomicAdd(&s_hgrad[OFF_B1 + lane], ds);
            atomicAdd(&s_hgrad[0 * DIM + lane], ds * g0);
            atomicAdd(&s_hgrad[1 * DIM + lane], ds * g1);
            atomicAdd(&s_hgrad[2 * DIM + lane], ds * g2);
        }

        #pragma unroll 1
        for (int pat = 0; pat < N_PATTERNS; ++pat) {
            uint32_t idxs[4] = {
                s_pat[wid][pat * 4 + 0],
                s_pat[wid][pat * 4 + 1],
                s_pat[wid][pat * 4 + 2],
                s_pat[wid][pat * 4 + 3]
            };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t idx = idxs[r];
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idx) dup = true;
                if (dup) continue;
                uint32_t cnt = 1u;
                float g_val = d_emb[r];
                for (int nxt = r + 1; nxt < 4; ++nxt) {
                    if (idxs[nxt] == idx) {
                        cnt += 1u;
                        g_val += d_emb[nxt];
                    }
                }
                uint32_t state = bucket_off + idx;
                size_t base = (size_t)state * DIM;
                if (lane < DIM) atomicAdd(&emb_grad[base + lane], g_val);
                if (lane == 0) {
                    if (emb_seen[state] < 1000000000u) atomicAdd(&emb_seen[state], cnt);
                    if (atomicAdd(&emb_hits[state], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = state;
                    }
                }
            }
        }
    }

    __syncthreads();
    float* __restrict__ hgrad = head_grad + (size_t)gid * HEAD_LEN;
    for (int i = tid; i < HEAD_LEN; i += WG_THREADS) {
        float v = s_hgrad[i];
        if (v != 0.0f) atomicAdd(&hgrad[i], v);
    }
    if (tid < 4) {
        atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
    }
}

__global__ void __launch_bounds__(64, 8) pn_update_emb_adamw_kernel(
    int main_dim,
    int skip_dim,
    int stride,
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
    const int k = threadIdx.x;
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

        if (k < stride) {
            size_t off = (size_t)state * stride + k;
            float gj = emb_grad[off] / (float)hits;
            float m = B1 * emb_m[off] + (1.0f - B1) * gj;
            float v = B2 * emb_v[off] + (1.0f - B2) * gj * gj;
            float step = (m / c1) / (sqrtf(v / c2) + 1e-8f);
            float clip = (k < main_dim) ? 0.5f : 1.0f;
            float e = emb[off] * decay_mul - lr * step;
            emb[off] = fminf(fmaxf(e, -clip), clip);
            emb_m[off] = m;
            emb_v[off] = v;
            emb_grad[off] = 0.0f;
        }
        if (k == 0) {
            emb_step[state] = step_n;
            emb_hits[state] = 0u;
        }
    }
}

__global__ void pn_update_heads_adamw_kernel(
    int num_groups,
    int head_len,
    int main_dim,
    int use_film,
    int n_slots,
    int w2_dim,
    int ord_pw,
    float dense_decay,
    const GroupMeta* __restrict__ groups,
    float* __restrict__ heads,
    float* __restrict__ head_m,
    float* __restrict__ head_v,
    uint64_t* __restrict__ head_step,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    double* __restrict__ metrics
) {
    int gid = blockIdx.x;
    if (gid >= num_groups) return;
    int tid = threadIdx.x;
    GroupMeta gm = groups[gid];
    float cnt = group_stats[gid * 4 + 3];
    if (cnt <= 0.0f) return;

    uint32_t phase = gm.phase;
    float lr = gm.dense_lr;
    float inv_cnt = 1.0f / cnt;
    uint64_t step_n = head_step[phase] + 1ULL;
    const float B1 = 0.9f, B2 = 0.999f;
    float c1 = 1.0f - powf(B1, (float)step_n);
    float c2 = 1.0f - powf(B2, (float)step_n);

    int off_b1 = n_slots * PN_GLOBALS * main_dim;
    int off_gamma = off_b1 + n_slots * main_dim;
    int off_w2 = off_gamma + (use_film ? n_slots * main_dim : 0);
    int w2_in = (main_dim == 16) ? (ord_pw ? (4 * (main_dim / 2)) : (4 * main_dim)) : (4 * n_slots * (main_dim / 2));
    int off_b2 = (w2_dim == 0) ? head_len : (off_w2 + w2_in * w2_dim);
    int off_out = (w2_dim == 0) ? head_len : (off_b2 + w2_dim);
    int off_bias = head_len - 1;

    size_t h_off = (size_t)phase * head_len;
    size_t g_off = (size_t)gid * head_len;
    for (int i = tid; i < head_len; i += blockDim.x) {
        float g = head_grad[g_off + i] * inv_cnt;
        float m = B1 * head_m[h_off + i] + (1.0f - B1) * g;
        float v = B2 * head_v[h_off + i] + (1.0f - B2) * g * g;
        float step = (m / c1) / (sqrtf(v / c2) + 1e-8f);
        bool is_bias = (i >= off_b1 && i < off_gamma) || (i >= off_b2 && i < off_out) || (i == off_bias);
        bool is_gamma = (use_film != 0) && (i >= off_gamma && i < off_w2);
        float w = heads[h_off + i];
        if (is_gamma) {
            w = w - lr * dense_decay * (w - 1.0f) - lr * step;
            w = fminf(fmaxf(w, 0.05f), 3.99f);
        } else if (is_bias) {
            w = w - lr * step;
        } else {
            w = w * (1.0f - lr * dense_decay) - lr * step;
        }
        heads[h_off + i] = w;
        head_m[h_off + i] = m;
        head_v[h_off + i] = v;
        head_grad[g_off + i] = 0.0f;
    }
    if (tid == 0) {
        head_step[phase] = step_n;
        atomicAdd(&metrics[0], (double)group_stats[gid * 4 + 0]);
        atomicAdd(&metrics[1], (double)group_stats[gid * 4 + 1]);
        atomicAdd(&metrics[2], (double)cnt);
        for (int k = 0; k < 4; ++k) group_stats[gid * 4 + k] = 0.0f;
    }
}

__global__ void pn_update_mob_bias_kernel(
    int num_groups,
    float lin_l2,
    const GroupMeta* __restrict__ groups,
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
    uint32_t* __restrict__ bias_hits
) {
    int gid = blockIdx.x;
    if (gid >= num_groups) return;
    int tid = threadIdx.x;
    uint32_t phase = groups[gid].phase;
    float lr = groups[gid].lin_lr;
    if (tid < MOB_COUNT) {
        uint32_t slot = phase * MOB_COUNT + (uint32_t)tid;
        uint32_t h = mob_hits[slot];
        if (h > 0u) {
            float g = mob_grad[slot] + lin_l2 * mob_w[slot] * (float)h;
            float sq = mob_sq[slot] + mob_g2[slot];
            mob_sq[slot] = sq;
            mob_w[slot] -= lr * g / (sqrtf(sq) + 1e-8f);
            mob_seen[slot] += h;
            mob_grad[slot] = 0.0f;
            mob_g2[slot] = 0.0f;
            mob_hits[slot] = 0u;
        }
    } else if (tid == MOB_COUNT) {
        uint32_t h = bias_hits[phase];
        if (h > 0u) {
            float g = bias_grad[phase];
            float sq = bias_sq[phase] + bias_g2[phase];
            bias_sq[phase] = sq;
            bias_w[phase] -= lr * g / (sqrtf(sq) + 1e-8f);
            bias_seen[phase] += h;
            bias_grad[phase] = 0.0f;
            bias_g2[phase] = 0.0f;
            bias_hits[phase] = 0u;
        }
    }
}

__global__ void pn_zero_counter_kernel(uint32_t* cnt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *cnt = 0u;
}

extern "C" {

int pure_nnue_head_len(int main_dim, int skip_dim, int use_film, int n_slots, int w2_dim, int shared_skip, int ord_pw) {
    return calc_head_len(main_dim, skip_dim, use_film, n_slots, w2_dim, shared_skip, ord_pw);
}

int pure_nnue_upload_tables(
    const uint8_t* pat_nsq,
    const uint8_t* pat_coords,
    const uint32_t* pat_offsets
) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(cp_pat_nsq), pat_nsq, N_PATTERNS * sizeof(uint8_t)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(cp_pat_coords), pat_coords, N_PATTERNS * PN_DIRS * MAX_PAT_SQ * sizeof(uint8_t)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(cp_pat_offsets), pat_offsets, N_PATTERNS * sizeof(uint32_t)));
    return 0;
}

PureNnueState* pure_nnue_create(
    int arch_id,
    int main_dim,
    int skip_dim,
    int n_buckets,
    int use_film,
    int n_slots,
    int w2_dim,
    int shared_skip,
    int parity_buckets,
    int ord_pw,
    uint32_t weight_count,
    uint32_t block_cap,
    uint32_t batch_size,
    float emb_decay,
    float dense_decay,
    float lin_l2,
    float huber_delta,
    const float* h_init_emb,
    const float* h_init_heads,
    const float* h_init_mob,
    const float* h_init_bias
) {
    PureNnueState* s = new PureNnueState();
    memset(s, 0, sizeof(PureNnueState));
    s->arch_id = arch_id;
    s->main_dim = main_dim;
    s->skip_dim = skip_dim;
    s->stride = main_dim + skip_dim;
    s->n_buckets = n_buckets;
    s->use_film = use_film;
    s->n_slots = n_slots;
    s->w2_dim = w2_dim;
    s->shared_skip = shared_skip;
    s->parity_buckets = parity_buckets;
    s->ord_pw = ord_pw;
    s->ord_phase_start = 0;
    s->ord_num_phases = PHASE_COUNT;
    s->head_len = calc_head_len(main_dim, skip_dim, use_film, n_slots, w2_dim, shared_skip, ord_pw);
    s->b_wg = (main_dim == 16 || (main_dim <= 32 && n_slots == 1 && w2_dim == 16)) ? 8 : 4;
    s->weight_count = weight_count;
    s->block_cap = block_cap;
    s->batch_size = batch_size;
    s->emb_decay = emb_decay;
    s->dense_decay = dense_decay;
    s->lin_l2 = lin_l2;
    s->huber_delta = huber_delta;

    size_t total_states = (size_t)n_buckets * weight_count;
    size_t total_emb = total_states * (size_t)s->stride;
    size_t total_heads = (size_t)PHASE_COUNT * (size_t)s->head_len;
    size_t total_mob = (size_t)PHASE_COUNT * MOB_COUNT;

    if (hipStreamCreate(&s->stream) != hipSuccess) return nullptr;
    hipMalloc(&s->d_emb, total_emb * sizeof(float));
    hipMalloc(&s->d_emb_m, total_emb * sizeof(float));
    hipMalloc(&s->d_emb_v, total_emb * sizeof(float));
    hipMalloc(&s->d_emb_step, total_states * sizeof(uint32_t));
    hipMalloc(&s->d_emb_seen, total_states * sizeof(uint32_t));
    hipMalloc(&s->d_emb_grad, total_emb * sizeof(float));
    hipMalloc(&s->d_emb_hits, total_states * sizeof(uint32_t));
    hipMalloc(&s->d_emb_touched, MAX_TOUCHED * sizeof(uint32_t));
    hipMalloc(&s->d_emb_touched_cnt, sizeof(uint32_t));

    hipMalloc(&s->d_mob_w, total_mob * sizeof(float));
    hipMalloc(&s->d_mob_sq, total_mob * sizeof(float));
    hipMalloc(&s->d_mob_seen, total_mob * sizeof(uint32_t));
    hipMalloc(&s->d_mob_grad, total_mob * sizeof(float));
    hipMalloc(&s->d_mob_g2, total_mob * sizeof(float));
    hipMalloc(&s->d_mob_hits, total_mob * sizeof(uint32_t));

    hipMalloc(&s->d_bias_w, PHASE_COUNT * sizeof(float));
    hipMalloc(&s->d_bias_sq, PHASE_COUNT * sizeof(float));
    hipMalloc(&s->d_bias_seen, PHASE_COUNT * sizeof(uint32_t));
    hipMalloc(&s->d_bias_grad, PHASE_COUNT * sizeof(float));
    hipMalloc(&s->d_bias_g2, PHASE_COUNT * sizeof(float));
    hipMalloc(&s->d_bias_hits, PHASE_COUNT * sizeof(uint32_t));

    hipMalloc(&s->d_heads, total_heads * sizeof(float));
    hipMalloc(&s->d_head_m, total_heads * sizeof(float));
    hipMalloc(&s->d_head_v, total_heads * sizeof(float));
    hipMalloc(&s->d_head_step, PHASE_COUNT * sizeof(uint64_t));
    hipMalloc(&s->d_head_grad, (size_t)MAX_GROUPS * s->head_len * sizeof(float));
    hipMalloc(&s->d_group_stats, (size_t)MAX_GROUPS * 4 * sizeof(float));
    hipMalloc(&s->d_metrics, 4 * sizeof(double));

    for (int sl = 0; sl < 2; ++sl) {
        hipMalloc(&s->d_records[sl], (size_t)MAX_GROUPS * block_cap * sizeof(RawRecord));
        hipMalloc(&s->d_groups[sl], (size_t)MAX_GROUPS * sizeof(GroupMeta));
        hipMalloc(&s->d_bucket_emb_lr[sl], (size_t)MAX_BUCKETS * sizeof(float));
        hipEventCreateWithFlags(&s->slot_done[sl], hipEventDisableTiming);
        hipEventRecord(s->slot_done[sl], s->stream);
    }

    hipMemcpy(s->d_emb, h_init_emb, total_emb * sizeof(float), hipMemcpyHostToDevice);
    hipMemset(s->d_emb_m, 0, total_emb * sizeof(float));
    hipMemset(s->d_emb_v, 0, total_emb * sizeof(float));
    hipMemset(s->d_emb_step, 0, total_states * sizeof(uint32_t));
    hipMemset(s->d_emb_seen, 0, total_states * sizeof(uint32_t));
    hipMemset(s->d_emb_grad, 0, total_emb * sizeof(float));
    hipMemset(s->d_emb_hits, 0, total_states * sizeof(uint32_t));
    hipMemset(s->d_emb_touched_cnt, 0, sizeof(uint32_t));

    if (h_init_mob != nullptr) {
        hipMemcpy(s->d_mob_w, h_init_mob, total_mob * sizeof(float), hipMemcpyHostToDevice);
    } else {
        hipMemset(s->d_mob_w, 0, total_mob * sizeof(float));
    }
    hipMemset(s->d_mob_sq, 0, total_mob * sizeof(float));
    hipMemset(s->d_mob_seen, 0, total_mob * sizeof(uint32_t));
    hipMemset(s->d_mob_grad, 0, total_mob * sizeof(float));
    hipMemset(s->d_mob_g2, 0, total_mob * sizeof(float));
    hipMemset(s->d_mob_hits, 0, total_mob * sizeof(uint32_t));

    hipMemcpy(s->d_bias_w, h_init_bias, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice);
    hipMemset(s->d_bias_sq, 0, PHASE_COUNT * sizeof(float));
    hipMemset(s->d_bias_seen, 0, PHASE_COUNT * sizeof(uint32_t));
    hipMemset(s->d_bias_grad, 0, PHASE_COUNT * sizeof(float));
    hipMemset(s->d_bias_g2, 0, PHASE_COUNT * sizeof(float));
    hipMemset(s->d_bias_hits, 0, PHASE_COUNT * sizeof(uint32_t));

    hipMemcpy(s->d_heads, h_init_heads, total_heads * sizeof(float), hipMemcpyHostToDevice);
    hipMemset(s->d_head_m, 0, total_heads * sizeof(float));
    hipMemset(s->d_head_v, 0, total_heads * sizeof(float));
    hipMemset(s->d_head_step, 0, PHASE_COUNT * sizeof(uint64_t));
    hipMemset(s->d_head_grad, 0, (size_t)MAX_GROUPS * s->head_len * sizeof(float));
    hipMemset(s->d_group_stats, 0, (size_t)MAX_GROUPS * 4 * sizeof(float));
    hipMemset(s->d_metrics, 0, 4 * sizeof(double));
    hipDeviceSynchronize();
    return s;
}

void pure_nnue_set_ord16_range(PureNnueState* s, int phase_start, int num_phases) {
    if (!s) return;
    s->ord_phase_start = phase_start;
    s->ord_num_phases = (num_phases > 0) ? num_phases : PHASE_COUNT;
}

int pure_nnue_reset_epoch_stats(PureNnueState* s) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemsetAsync(s->d_metrics, 0, 4 * sizeof(double), s->stream));
    return 0;
}

int pure_nnue_train_superblock(
    PureNnueState* s,
    int num_groups,
    const GroupMeta* h_groups,
    const RawRecord* h_records,
    uint32_t total_records,
    const float* h_bucket_emb_lr
) {
    if (num_groups <= 0) return 0;
    int sl = s->cur_slot;
    s->cur_slot ^= 1;
    HIP_CHECK(hipEventSynchronize(s->slot_done[sl]));
    HIP_CHECK(hipMemcpyAsync(s->d_records[sl], h_records, (size_t)total_records * sizeof(RawRecord), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_groups[sl], h_groups, (size_t)num_groups * sizeof(GroupMeta), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_bucket_emb_lr[sl], h_bucket_emb_lr, (size_t)s->n_buckets * sizeof(float), hipMemcpyHostToDevice, s->stream));

    uint32_t max_cnt = 0;
    for (int g = 0; g < num_groups; ++g) if (h_groups[g].count > max_cnt) max_cnt = h_groups[g].count;

    int wgs_per_group = ((int)s->batch_size + s->b_wg - 1) / s->b_wg;
    int total_wgs = num_groups * wgs_per_group;
    int wg_threads = s->b_wg * 32;

    for (uint32_t chunk = 0; chunk < max_cnt; chunk += s->batch_size) {
        #define LAUNCH_PN(MD, SD, BW, FM, SL, W2, SS) \
            hipLaunchKernelGGL( \
                (pure_nnue_fwd_bwd_kernel<MD, SD, BW, FM, SL, W2, SS>), \
                dim3(total_wgs), dim3(wg_threads), 0, s->stream, \
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->parity_buckets, s->weight_count, s->huber_delta, \
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w, \
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen, \
                s->d_emb_touched, s->d_emb_touched_cnt, s->d_mob_grad, s->d_mob_g2, s->d_mob_hits, \
                s->d_bias_grad, s->d_bias_g2, s->d_bias_hits \
            )
        if (s->main_dim == 16 && s->w2_dim == 0) {
            hipLaunchKernelGGL(
                (ord16_fwd_bwd_kernel<8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->main_dim == 16 && s->ord_pw == 0 && s->w2_dim == 8) {
            hipLaunchKernelGGL(
                (ord16_v2_fwd_bwd_kernel<8, 8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->main_dim == 16 && s->ord_pw == 0 && s->w2_dim == 16) {
            hipLaunchKernelGGL(
                (ord16_v2_fwd_bwd_kernel<16, 8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->main_dim == 16 && s->ord_pw == 1 && s->w2_dim == 8) {
            hipLaunchKernelGGL(
                (ord16_pw_fwd_bwd_kernel<8, 8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->main_dim == 16 && s->ord_pw == 1 && s->w2_dim == 16) {
            hipLaunchKernelGGL(
                (ord16_pw_fwd_bwd_kernel<16, 8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->main_dim == 16 && s->ord_pw == 1 && s->w2_dim == 32) {
            hipLaunchKernelGGL(
                (ord16_pw_fwd_bwd_kernel<32, 8>),
                dim3(total_wgs), dim3(wg_threads), 0, s->stream,
                num_groups, (int)chunk, wgs_per_group, s->n_buckets, s->ord_phase_start, s->ord_num_phases, s->weight_count, s->huber_delta,
                s->d_groups[sl], s->d_records[sl], s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w,
                s->d_head_grad, s->d_group_stats, s->d_emb_grad, s->d_emb_hits, s->d_emb_seen,
                s->d_emb_touched, s->d_emb_touched_cnt
            );
        } else if (s->shared_skip == 1 && s->n_slots == 1 && s->w2_dim == 16 && s->use_film == 0) {
            switch (s->arch_id) {
                case 1: LAUNCH_PN(32, 0, 8, 0, 1, 16, 1); break;
                case 5: LAUNCH_PN(64, 0, 4, 0, 1, 16, 1); break;
                default: return -1;
            }
        } else if (s->shared_skip == 0 && s->n_slots == 1 && s->w2_dim == 16) {
            if (s->use_film == 0) {
                switch (s->arch_id) {
                    case 0: LAUNCH_PN(24, 8, 8, 0, 1, 16, 0); break;
                    case 1: LAUNCH_PN(32, 0, 8, 0, 1, 16, 0); break;
                    case 2: LAUNCH_PN(32, 8, 8, 0, 1, 16, 0); break;
                    case 3: LAUNCH_PN(56, 8, 4, 0, 1, 16, 0); break;
                    case 4: LAUNCH_PN(48, 8, 4, 0, 1, 16, 0); break;
                    case 5: LAUNCH_PN(64, 0, 4, 0, 1, 16, 0); break;
                    default: return -1;
                }
            } else {
                switch (s->arch_id) {
                    case 0: LAUNCH_PN(24, 8, 8, 1, 1, 16, 0); break;
                    case 1: LAUNCH_PN(32, 0, 8, 1, 1, 16, 0); break;
                    case 2: LAUNCH_PN(32, 8, 8, 1, 1, 16, 0); break;
                    case 3: LAUNCH_PN(56, 8, 4, 1, 1, 16, 0); break;
                    case 4: LAUNCH_PN(48, 8, 4, 1, 1, 16, 0); break;
                    case 5: LAUNCH_PN(64, 0, 4, 1, 1, 16, 0); break;
                    default: return -1;
                }
            }
        } else if (s->shared_skip == 0 && s->n_slots == 2 && s->w2_dim == 16 && s->use_film == 0) {
            switch (s->arch_id) {
                case 2: LAUNCH_PN(32, 8, 4, 0, 2, 16, 0); break;
                case 3: LAUNCH_PN(56, 8, 4, 0, 2, 16, 0); break;
                default: return -1;
            }
        } else if (s->shared_skip == 0 && s->n_slots == 1 && s->w2_dim == 32 && s->use_film == 0) {
            switch (s->arch_id) {
                case 2: LAUNCH_PN(32, 8, 4, 0, 1, 32, 0); break;
                case 3: LAUNCH_PN(56, 8, 4, 0, 1, 32, 0); break;
                default: return -1;
            }
        } else if (s->shared_skip == 0 && s->n_slots == 2 && s->w2_dim == 32 && s->use_film == 0) {
            switch (s->arch_id) {
                case 2: LAUNCH_PN(32, 8, 4, 0, 2, 32, 0); break;
                case 3: LAUNCH_PN(56, 8, 4, 0, 2, 32, 0); break;
                default: return -1;
            }
        } else {
            return -1;
        }
        #undef LAUNCH_PN

        int emb_threads = (s->stride <= 32) ? 32 : 64;
        hipLaunchKernelGGL(
            pn_update_emb_adamw_kernel,
            dim3(512), dim3(emb_threads), 0, s->stream,
            s->main_dim, s->skip_dim, s->stride, s->weight_count, s->emb_decay,
            s->d_bucket_emb_lr[sl], s->d_emb_touched, s->d_emb_touched_cnt,
            s->d_emb, s->d_emb_m, s->d_emb_v, s->d_emb_step, s->d_emb_grad, s->d_emb_hits
        );
        hipLaunchKernelGGL(pn_zero_counter_kernel, dim3(1), dim3(1), 0, s->stream, s->d_emb_touched_cnt);
        hipLaunchKernelGGL(
            pn_update_heads_adamw_kernel,
            dim3(num_groups), dim3(256), 0, s->stream,
            num_groups, s->head_len, s->main_dim, s->use_film, s->n_slots, s->w2_dim, s->ord_pw, s->dense_decay,
            s->d_groups[sl], s->d_heads, s->d_head_m, s->d_head_v, s->d_head_step,
            s->d_head_grad, s->d_group_stats, s->d_metrics
        );
        if (s->main_dim != 16) {
            hipLaunchKernelGGL(
                pn_update_mob_bias_kernel,
                dim3(num_groups), dim3(160), 0, s->stream,
                num_groups, s->lin_l2, s->d_groups[sl],
                s->d_mob_w, s->d_mob_sq, s->d_mob_seen, s->d_mob_grad, s->d_mob_g2, s->d_mob_hits,
                s->d_bias_w, s->d_bias_sq, s->d_bias_seen, s->d_bias_grad, s->d_bias_g2, s->d_bias_hits
            );
        }
    }
    HIP_CHECK(hipEventRecord(s->slot_done[sl], s->stream));
    return 0;
}

int pure_nnue_get_metrics(PureNnueState* s, double* h_metrics) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_metrics, s->d_metrics, 3 * sizeof(double), hipMemcpyDeviceToHost));
    return 0;
}

int pure_nnue_download_weights(
    PureNnueState* s,
    float* h_emb,
    uint32_t* h_emb_seen,
    float* h_heads,
    float* h_mob_w,
    uint32_t* h_mob_seen,
    float* h_bias_w
) {
    size_t total_states = (size_t)s->n_buckets * s->weight_count;
    size_t total_emb = total_states * (size_t)s->stride;
    size_t total_heads = (size_t)PHASE_COUNT * (size_t)s->head_len;
    size_t total_mob = (size_t)PHASE_COUNT * MOB_COUNT;
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_emb, s->d_emb, total_emb * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_emb_seen, s->d_emb_seen, total_states * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_heads, s->d_heads, total_heads * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_w, s->d_mob_w, total_mob * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_seen, s->d_mob_seen, total_mob * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_bias_w, s->d_bias_w, PHASE_COUNT * sizeof(float), hipMemcpyDeviceToHost));
    return 0;
}

void pure_nnue_destroy(PureNnueState* s) {
    if (!s) return;
    hipStreamSynchronize(s->stream);
    hipFree(s->d_emb); hipFree(s->d_emb_m); hipFree(s->d_emb_v);
    hipFree(s->d_emb_step); hipFree(s->d_emb_seen); hipFree(s->d_emb_grad);
    hipFree(s->d_emb_hits); hipFree(s->d_emb_touched); hipFree(s->d_emb_touched_cnt);
    hipFree(s->d_mob_w); hipFree(s->d_mob_sq); hipFree(s->d_mob_seen);
    hipFree(s->d_mob_grad); hipFree(s->d_mob_g2); hipFree(s->d_mob_hits);
    hipFree(s->d_bias_w); hipFree(s->d_bias_sq); hipFree(s->d_bias_seen);
    hipFree(s->d_bias_grad); hipFree(s->d_bias_g2); hipFree(s->d_bias_hits);
    hipFree(s->d_heads); hipFree(s->d_head_m); hipFree(s->d_head_v);
    hipFree(s->d_head_step); hipFree(s->d_head_grad); hipFree(s->d_group_stats);
    hipFree(s->d_metrics);
    for (int sl = 0; sl < 2; ++sl) {
        hipFree(s->d_records[sl]); hipFree(s->d_groups[sl]); hipFree(s->d_bucket_emb_lr[sl]);
        hipEventDestroy(s->slot_done[sl]);
    }
    hipStreamDestroy(s->stream);
    delete s;
}

} // extern "C"
