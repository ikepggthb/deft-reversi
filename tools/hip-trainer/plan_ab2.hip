// Stage-2 AMD ROCm/HIP GPU structural enhancement kernels for Plan A (A5..A8) and Plan B (B3..B6).
// Features:
// - Full 64B/state pure NNUE (48d+8d 4-Group+8d Skip OR 56d+8d Skip)
// - Direct Geometric Cross-Interactions: Horz x Vert (Plan A & B) and Edge x AdjCorners (Plan B)
// - Exact D4 8-symmetry invariance for Plan B (0.0000 mirror drift)
// - W2 wider hidden layer (SECOND=16 or 32)
// - Configurable bucket count (1, 3, or 6) + Phase FiLM channel scaling (gamma[phase])
// - Tighter i8 quantization scale (128 or 256 -> [-0.5, 0.5] for 1 extra bit of free precision)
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

static constexpr int DIRS = 4;
static constexpr int PHASE_COUNT = 60;
static constexpr int MOB_COUNT = 128;
static constexpr int MAX_PAT = 14;
static constexpr int MAX_FEAT = 56;
static constexpr int MAX_PAT_SQ = 10;
static constexpr int MAX_GLOB = 11;
static constexpr int SKIP_DIM = 8;
static constexpr int MAX_GROUPS = 16;
static constexpr int MAX_BUCKETS = 6;
static constexpr uint32_t MAX_TOUCHED = 524288;
static constexpr int B_WG = 4; // 4 boards/WG = 128 threads (4 Wave32s), <= 25 KiB LDS!

// Stage-2 Arch IDs:
// 0: A5_4Grp64B_Axis     (14pat, 48+8+8=64B, 6 bkt, SECOND=16, 2Slot+4Grp+AxisCross, scale 128)
// 1: A6_56d_Axis         (14pat, 56+8=64B,   6 bkt, SECOND=16, 2Slot+AxisCross,      scale 128)
// 2: A7_4Grp64B_W32_S256 (14pat, 48+8+8=64B, 6 bkt, SECOND=32, 2Slot+4Grp+AxisCross, scale 256)
// 3: A8_4Grp64B_3BktFiLM (14pat, 48+8+8=64B, 3 bkt, SECOND=32, FiLM,                 scale 256)
// 4: B3_Line46_Geo32     (Line46 114.8k, 56+8=64B, 6 bkt, SECOND=32, D4+GeoCross,    scale 256)
// 5: B4_Line46P_Geo32    (Line46+ 206.6k, 56+8=64B, 6 bkt, SECOND=32, D4+GeoCross,   scale 256)
// 6: B5_Line46P_3BktFiLM (Line46+ 206.6k, 56+8=64B, 3 bkt, SECOND=32, D4+Geo+FiLM,   scale 256)
// 7: B6_Line46P_1BktFiLM (Line46+ 206.6k, 56+8=64B, 1 bkt, SECOND=32, D4+Geo+FiLM,   scale 256)
// 8: A8_W16              (Same as A8, SECOND=16 -> 37.1ns W2 AVX-VNNI!)
// 9: B5_W16              (Same as B5, SECOND=16 -> 74.5ns W2 AVX-VNNI!)
// 10: B5_W16_224         (Same as B5_W16, 224->16: S_card C4 + S_diag adj2 + RC + EC -> 51.1ns W2!)

__constant__ int c2_n_patterns;
__constant__ int c2_n_features;
__constant__ uint8_t c2_pat_nsq[MAX_PAT];
__constant__ uint8_t c2_pat_coords[MAX_PAT][DIRS][MAX_PAT_SQ];
__constant__ uint32_t c2_pat_offsets[MAX_PAT];
__constant__ uint8_t c2_pat_slot[MAX_PAT];
__constant__ uint8_t c2_pat_grp4[MAX_PAT];
__constant__ uint8_t c2_edge_stab[65536];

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

struct Layout2 {
    int is_plan_b;    // 0: Plan A, 1: Plan B (exact D4)
    int n_buckets;    // 1, 3, or 6
    int use_film;     // 0 or 1 (per-phase gamma scaling on main embeddings)
    int second;       // 16 or 32
    int main_dim;     // 48 or 56
    int local_dim;    // 8 (A5/A7/A8 4-group) or 0 (A6, B3..B6)
    int emb_dim;      // 64 always! (main_dim + local_dim + 8)
    int main_pw;      // 24 or 28
    int n_c4_blocks;  // 1 (Plan A) or 2 (Plan B: S_card + S_diag)
    int local_in;     // A5/A7/A8: 24(D)+16(4grp)+24(Axis)=64; A6: 28(D)+28(Axis)=56; B3..B6: 28(Dc)+28(Dd)+28(RC)+28(EC)=112
    int n_b1_total;   // A5/A7/A8: 48+32=80; A6: 56; B3..B6: 56+56=112
    int n_gamma;      // 0 if !use_film else n_b1_total
    float emb_clip;   // 1.0f (scale 128) or 0.5f (scale 256)
    float emb_qscale; // 128.0f or 256.0f

    int off_w1_glob;
    int off_b1;
    int off_gamma;
    int off_w2_c4;
    int off_w2_loc;
    int off_b2;
    int off_out;
    int off_skip_w;
    int off_bias;
    int head_len;
};

__host__ __device__ constexpr Layout2 make_layout2(int arch_id) {
    Layout2 L{};
    L.is_plan_b = (arch_id >= 4 && arch_id != 8) ? 1 : 0;
    L.n_buckets = (arch_id == 7) ? 1 : ((arch_id == 3 || arch_id == 6 || arch_id >= 8) ? 3 : 6);
    L.use_film = (arch_id == 3 || arch_id == 6 || arch_id >= 7) ? 1 : 0;
    L.second = (arch_id >= 2 && arch_id <= 7) ? 32 : 16;
    L.local_dim = (arch_id == 0 || arch_id == 2 || arch_id == 3 || arch_id == 8) ? 8 : 0;
    L.main_dim = (L.local_dim == 8) ? 48 : 56;
    L.emb_dim = 64; // main_dim + local_dim + 8 == 64 ALWAYS!
    L.main_pw = L.main_dim / 2;
    L.n_c4_blocks = L.is_plan_b ? 2 : 1;
    if (!L.is_plan_b) {
        L.local_in = (L.local_dim == 8) ? (24 + 16 + 24) : (28 + 28); // 64 or 56
        L.n_b1_total = (L.local_dim == 8) ? (48 + 32) : 56;           // 80 or 56
    } else {
        L.local_in = (arch_id == 10) ? (28 * 2) : (28 * 4); // 10: RC+EC (56); else Dc+Dd+RC+EC (112)
        L.n_b1_total = 112;  // 56 Card + 56 Diag
    }
    L.n_gamma = L.use_film ? L.n_b1_total : 0;
    L.emb_clip = (arch_id >= 2) ? 0.5f : 1.0f;
    L.emb_qscale = (arch_id >= 2) ? 256.0f : 128.0f;

    L.off_w1_glob = 0;
    L.off_b1 = MAX_GLOB * L.n_b1_total;
    L.off_gamma = L.off_b1 + L.n_b1_total;
    L.off_w2_c4 = L.off_gamma + L.n_gamma;
    L.off_w2_loc = L.off_w2_c4 + L.n_c4_blocks * 4 * L.main_pw * L.second;
    L.off_b2 = L.off_w2_loc + L.local_in * L.second;
    L.off_out = L.off_b2 + L.second;
    L.off_skip_w = L.off_out + L.second;
    L.off_bias = L.off_skip_w + SKIP_DIM;
    L.head_len = L.off_bias + 1;
    return L;
}

__host__ __device__ __forceinline__ uint32_t phase_to_bucket(uint32_t phase, int n_buckets) {
    if (n_buckets == 1) return 0u;
    if (n_buckets == 3) {
        uint32_t b = phase / 20u;
        return (b < 3u) ? b : 2u;
    }
    uint32_t b = phase / 10u;
    return (b < 6u) ? b : 5u;
}

struct PlanAB2State {
    int arch_id;
    Layout2 L;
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

    uint32_t* d_mirror_idx;
    uint8_t* d_is_mir_flag;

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

__device__ __forceinline__ uint64_t get_moves2(uint64_t p, uint64_t o) {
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
__device__ __forceinline__ uint64_t adj8_2(uint64_t b) {
    uint64_t lr = ((b & 0x7f7f7f7f7f7f7f7fULL) << 1) | ((b & 0xfefefefefefefefeULL) >> 1);
    uint64_t h = b | lr;
    return lr | (h << 8) | (h >> 8);
}
__device__ __forceinline__ uint32_t col_byte2(uint64_t b, int col) {
    uint32_t out = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) out |= (uint32_t)(((b >> (r * 8 + col)) & 1ULL) << r);
    return out;
}
__device__ __forceinline__ uint32_t stable_edge2(uint64_t p, uint64_t o) {
    uint32_t tp = (uint32_t)(p & 0xFFu), to = (uint32_t)(o & 0xFFu);
    uint32_t bp = (uint32_t)((p >> 56) & 0xFFu), bo = (uint32_t)((o >> 56) & 0xFFu);
    uint32_t lp = col_byte2(p, 0), lo = col_byte2(o, 0);
    uint32_t rp = col_byte2(p, 7), ro = col_byte2(o, 7);
    uint32_t st = c2_edge_stab[((tp | to) << 8) | tp];
    uint32_t sb = c2_edge_stab[((bp | bo) << 8) | bp];
    uint32_t sl = c2_edge_stab[((lp | lo) << 8) | lp] & 0x7Eu;
    uint32_t sr = c2_edge_stab[((rp | ro) << 8) | rp] & 0x7Eu;
    return __popc(st) + __popc(sb) + __popc(sl) + __popc(sr);
}
__device__ __forceinline__ void compute_globals2(uint64_t p, uint64_t o, uint32_t& mob_idx, float* out_g) {
    uint32_t own_m = __popcll(get_moves2(p, o));
    uint32_t opp_m = __popcll(get_moves2(o, p));
    uint32_t own_d = __popcll(p);
    mob_idx = 64u + own_m - opp_m;
    uint64_t empty = ~(p | o);
    uint64_t adj_e = adj8_2(empty);
    uint32_t my_f = __popcll(p & adj_e), op_f = __popcll(o & adj_e);
    uint32_t my_pm = __popcll(empty & adj8_2(o)), op_pm = __popcll(empty & adj8_2(p));
    const uint64_t CORNERS = 0x8100000000000081ULL;
    uint32_t my_c = __popcll(p & CORNERS), op_c = __popcll(o & CORNERS);
    uint32_t my_se = stable_edge2(p, o), op_se = stable_edge2(o, p);
    out_g[0] = (float)min(own_m * 4u, 127u) * (1.0f / 127.0f);
    out_g[1] = (float)min(opp_m * 4u, 127u) * (1.0f / 127.0f);
    out_g[2] = (float)min(own_d * 2u, 127u) * (1.0f / 127.0f);
    out_g[3] = (float)min(my_f * 4u, 127u) * (1.0f / 127.0f);
    out_g[4] = (float)min(op_f * 4u, 127u) * (1.0f / 127.0f);
    out_g[5] = (float)min(my_pm * 4u, 127u) * (1.0f / 127.0f);
    out_g[6] = (float)min(op_pm * 4u, 127u) * (1.0f / 127.0f);
    out_g[7] = (float)my_c * 0.25f;
    out_g[8] = (float)op_c * 0.25f;
    out_g[9] = (float)my_se * (1.0f / 28.0f);
    out_g[10] = (float)op_se * (1.0f / 28.0f);
}
__device__ __forceinline__ uint32_t extract_feat2(uint64_t p, uint64_t o, int pat, int rot) {
    int nsq = c2_pat_nsq[pat];
    uint32_t idx = 0;
    #pragma unroll
    for (int i = 0; i < MAX_PAT_SQ; ++i) {
        if (i < nsq) {
            uint8_t sq = c2_pat_coords[pat][rot][i];
            idx = idx * 3u + (uint32_t)(2 * ((p >> sq) & 1ULL) + ((o >> sq) & 1ULL));
        }
    }
    return c2_pat_offsets[pat] + idx;
}
__device__ __forceinline__ float screlu2(float x) { float c = fminf(fmaxf(x, 0.0f), 1.0f); return c * c; }
__device__ __forceinline__ float screlu_grad2(float x, float u) { return (x > 0.0f && x < 1.0f) ? (u * (2.0f * x)) : (u * 0.01f); }
__device__ __forceinline__ float clip_grad2(float x, float u) { return (x > 0.0f && x < 1.0f) ? u : (u * 0.01f); }
__device__ __forceinline__ float wave32_sum2(float v) {
    v += __shfl_xor(v, 16, 32); v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32); v += __shfl_xor(v, 2, 32); v += __shfl_xor(v, 1, 32);
    return v;
}
// Unconditional Wave32 shuffle helper (NEVER call __shfl inside a divergent ternary/if!)
__device__ __forceinline__ float shfl_pair_hi(float h0, float h1, int lane, int split, int in_lo) {
    float a = __shfl(h0, (lane + split) & 31, 32);
    float b = __shfl(h1, (lane - in_lo) & 31, 32);
    return (lane < in_lo) ? a : b;
}

__device__ __forceinline__ float load_emb2(
    const float* __restrict__ emb, uint32_t bucket_off, uint32_t raw_idx, int k,
    bool d4_exact, const uint32_t* __restrict__ mirror_idx, const uint8_t* __restrict__ is_mir_flag
) {
    if (!d4_exact) return emb[(size_t)(bucket_off + raw_idx) * 64 + k];
    uint32_t c = mirror_idx[raw_idx];
    uint8_t fl = is_mir_flag[raw_idx];
    if (fl == 1u) return emb[(size_t)(bucket_off + c) * 64 + (k ^ 1)];
    if (fl == 2u) return 0.5f * (emb[(size_t)(bucket_off + c) * 64 + k] + emb[(size_t)(bucket_off + c) * 64 + (k ^ 1)]);
    return emb[(size_t)(bucket_off + c) * 64 + k];
}
__device__ __forceinline__ float load_emb2_q(
    const float* __restrict__ emb, uint32_t bucket_off, uint32_t raw_idx, int k,
    bool d4_exact, float clip, float qscale,
    const uint32_t* __restrict__ mirror_idx, const uint8_t* __restrict__ is_mir_flag
) {
    float v = load_emb2(emb, bucket_off, raw_idx, k, d4_exact, mirror_idx, is_mir_flag);
    float q = rintf(fminf(fmaxf(v, -clip), clip) * qscale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return q / qscale;
}

// Forward+Backward kernel: head lives in L0/L1 global cache (uniform across WG!), only per-board acts in LDS (~24 KiB)
template<int ARCH_ID>
__global__ void __launch_bounds__(128, 2) plan_ab2_fwd_bwd_kernel(
    int num_groups,
    int chunk_start,
    int wgs_per_group,
    uint32_t weight_count,
    float huber_delta,
    const GroupMeta* __restrict__ groups,
    const RawRecord* __restrict__ records,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag,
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
    constexpr Layout2 L = make_layout2(ARCH_ID);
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
    const uint32_t bucket = phase_to_bucket(phase, L.n_buckets);
    const uint32_t bucket_off = bucket * weight_count;

    constexpr int C4_TOTAL = L.n_c4_blocks * 4 * L.main_pw;
    constexpr int LOC_TOTAL = L.local_in * 4;
    __shared__ uint32_t s_pat[B_WG][MAX_FEAT];
    __shared__ float s_glob[B_WG][MAX_GLOB];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_c4[B_WG][C4_TOTAL];
    __shared__ float s_loc[B_WG][LOC_TOTAL];
    __shared__ float s_d2[B_WG][DIRS * L.second];
    __shared__ float s_c4_g[B_WG][C4_TOTAL];
    __shared__ float s_loc_g[B_WG][LOC_TOTAL];
    __shared__ float s_skip_acc[B_WG][SKIP_DIM];

    const float* __restrict__ g_head = heads + (size_t)phase * L.head_len;
    float* __restrict__ g_hgrad = head_grad + (size_t)gid * L.head_len;

    const uint32_t rec_idx = base_rec + (uint32_t)wid;
    if (rec_idx >= gm.count) return;

    const RawRecord rec = records[gm.offset + rec_idx];
    const uint64_t p_bits = rec.player;
    const uint64_t o_bits = rec.opponent;
    const float target = (float)rec.value;

    // 1. Extract features + 11 globals
    const int n_pat = c2_n_patterns;
    const int n_feat = c2_n_features;
    for (int f = lane; f < n_feat; f += 32) {
        s_pat[wid][f] = extract_feat2(p_bits, o_bits, f >> 2, f & 3);
    }
    if (lane == 0) compute_globals2(p_bits, o_bits, s_mob[wid], s_glob[wid]);
    __builtin_amdgcn_wave_barrier();

    // 2. 8d Skip + mob + bias
    if (lane < SKIP_DIM) {
        float sa = 0.0f;
        for (int pat = 0; pat < n_pat; ++pat) {
            int r_end = (L.is_plan_b && pat == 11) ? 2 : 4;
            for (int r = 0; r < r_end; ++r) {
                uint32_t raw = s_pat[wid][pat * 4 + r];
                uint32_t st = L.is_plan_b ? mirror_idx[raw] : raw;
                sa += emb[(size_t)(bucket_off + st) * 64 + 56 + lane];
            }
        }
        s_skip_acc[wid][lane] = sa;
    }
    __builtin_amdgcn_wave_barrier();
    float sp = 0.0f;
    if (lane < SKIP_DIM) sp = s_skip_acc[wid][lane] * g_head[L.off_skip_w + lane];
    else if (lane == 8) sp = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];
    const float add_pred = wave32_sum2(sp);

    auto calc_base = [&](int b1_idx) -> float {
        float b = g_head[L.off_b1 + b1_idx];
        #pragma unroll
        for (int g = 0; g < MAX_GLOB; ++g) b += s_glob[wid][g] * g_head[L.off_w1_glob + g * L.n_b1_total + b1_idx];
        return b;
    };
    auto get_gamma = [&](int idx) -> float {
        if constexpr (L.use_film == 1) return g_head[L.off_gamma + idx];
        else return 1.0f;
    };

    // 3. Layer 1 accumulation (in registers!)
    constexpr int SPLIT = L.main_pw;       // 24 or 28
    constexpr int IN_LO = 32 - SPLIT;      // 8 or 4
    constexpr int PASS1_MAX = L.main_dim - 32; // 16 or 24

    float rawA[2][4], rawB[2][4];     // Plan A: S=A+B, D=A-B; Plan B: S_card, S_diag
    float preA[2][4], preB[2][4];
    float rawHv[2][2], preHv[2][2];   // Plan A: H_sum, V_sum (pats 0..3); Plan B: Row, Col (slot 0)
    float pre_loc[4], raw_loc[4];     // Plan A 4-group (8d*4)
    // Plan B extra registers: D_card, D_diag, Edge, AdjCorners
    float rawDc[2][4], preDc[2][4];
    float rawDd[2][4], preDd[2][4];
    float rawE[2][4],  preE[2][4];
    float rawK[2][4],  preK[2][4];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int ch = lane + p * 32;
        if (ch < L.main_dim) {
            if constexpr (L.is_plan_b == 0) {
                float a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;
                float r0=0,r1=0,r2=0,r3=0; // pats 0..3 (rows/cols)
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0 = emb[(size_t)(bucket_off + s_pat[wid][pat*4+0]) * 64 + ch];
                    float v1 = emb[(size_t)(bucket_off + s_pat[wid][pat*4+1]) * 64 + ch];
                    float v2 = emb[(size_t)(bucket_off + s_pat[wid][pat*4+2]) * 64 + ch];
                    float v3 = emb[(size_t)(bucket_off + s_pat[wid][pat*4+3]) * 64 + ch];
                    if (c2_pat_slot[pat] == 0) { a0+=v0; a1+=v1; a2+=v2; a3+=v3; }
                    else { b0+=v0; b1+=v1; b2+=v2; b3+=v3; }
                    if (pat < 4) { r0+=v0; r1+=v1; r2+=v2; r3+=v3; }
                }
                float gm_c = get_gamma(ch);
                float bk = calc_base(ch);
                rawA[p][0]=a0+b0; rawA[p][1]=a1+b1; rawA[p][2]=a2+b2; rawA[p][3]=a3+b3;
                rawB[p][0]=a0-b0; rawB[p][1]=a1-b1; rawB[p][2]=a2-b2; rawB[p][3]=a3-b3;
                rawHv[p][0] = 0.5f * (r0 + r2);
                rawHv[p][1] = 0.5f * (r1 + r3);
                for (int r = 0; r < 4; ++r) {
                    preA[p][r] = rawA[p][r] * gm_c + bk;
                    preB[p][r] = rawB[p][r] * gm_c + bk;
                }
                preHv[p][0] = rawHv[p][0] * gm_c + bk;
                preHv[p][1] = rawHv[p][1] * gm_c + bk;
            } else {
                // Plan B (Exact D4): Slot 0=CardRow, 1=CardEdge, 2=DiagLine, 3=DiagCorner
                float c0a=0,c1a=0,c2a=0,c3a=0, c0b=0,c1b=0,c2b=0,c3b=0;
                float d0a=0,d1a=0,d2a=0,d3a=0, d0b=0,d1b=0,d2b=0,d3b=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0 = load_emb2(emb, bucket_off, s_pat[wid][pat*4+0], ch, true, mirror_idx, is_mir_flag);
                    float v1 = load_emb2(emb, bucket_off, s_pat[wid][pat*4+1], ch, true, mirror_idx, is_mir_flag);
                    float v2 = load_emb2(emb, bucket_off, s_pat[wid][pat*4+2], ch, true, mirror_idx, is_mir_flag);
                    float v3 = load_emb2(emb, bucket_off, s_pat[wid][pat*4+3], ch, true, mirror_idx, is_mir_flag);
                    uint8_t sl = c2_pat_slot[pat];
                    if (sl == 0) { c0a+=v0; c1a+=v1; c2a+=v2; c3a+=v3; }
                    else if (sl == 1) { c0b+=v0; c1b+=v1; c2b+=v2; c3b+=v3; }
                    else if (sl == 2) { d0a+=v0; d1a+=v1; d2a+=v2; d3a+=v3; }
                    else { d0b+=v0; d1b+=v1; d2b+=v2; d3b+=v3; }
                }
                float gm_c = get_gamma(ch);
                float gm_d = get_gamma(L.main_dim + ch);
                float bk_c = calc_base(ch);
                float bk_d = calc_base(L.main_dim + ch);
                rawA[p][0]=c0a+c0b; rawA[p][1]=c1a+c1b; rawA[p][2]=c2a+c2b; rawA[p][3]=c3a+c3b;
                rawB[p][0]=d0a+d0b; rawB[p][1]=d1a+d1b; rawB[p][2]=d2a+d2b; rawB[p][3]=d3a+d3b;
                rawDc[p][0]=c0b-c0a; rawDc[p][1]=c1b-c1a; rawDc[p][2]=c2b-c2a; rawDc[p][3]=c3b-c3a;
                rawDd[p][0]=d0b-d0a; rawDd[p][1]=d1b-d1a; rawDd[p][2]=d2b-d2a; rawDd[p][3]=d3b-d3a;
                rawHv[p][0] = 0.5f * (c0a + c2a); // Row
                rawHv[p][1] = 0.5f * (c1a + c3a); // Col
                rawE[p][0]=c0b; rawE[p][1]=c1b; rawE[p][2]=c2b; rawE[p][3]=c3b;
                rawK[p][0]=0.5f*(d0b+d3b); rawK[p][1]=0.5f*(d1b+d0b);
                rawK[p][2]=0.5f*(d2b+d1b); rawK[p][3]=0.5f*(d3b+d2b);
                for (int r = 0; r < 4; ++r) {
                    preA[p][r]  = rawA[p][r]  * gm_c + bk_c;
                    preB[p][r]  = rawB[p][r]  * gm_d + bk_d;
                    preDc[p][r] = rawDc[p][r] * gm_c + bk_c;
                    preDd[p][r] = rawDd[p][r] * gm_d + bk_d;
                    preE[p][r]  = rawE[p][r]  * gm_c + bk_c;
                    preK[p][r]  = rawK[p][r]  * gm_d + bk_d;
                }
                preHv[p][0] = rawHv[p][0] * gm_c + bk_c;
                preHv[p][1] = rawHv[p][1] * gm_c + bk_c;
            }
        }
    }
    if constexpr (L.local_dim == 8) {
        int g4 = lane >> 3, lch = lane & 7;
        float l0=0,l1=0,l2=0,l3=0;
        for (int pat = 0; pat < n_pat; ++pat) {
            if (c2_pat_grp4[pat] == g4) {
                l0 += emb[(size_t)(bucket_off + s_pat[wid][pat*4+0]) * 64 + 48 + lch];
                l1 += emb[(size_t)(bucket_off + s_pat[wid][pat*4+1]) * 64 + 48 + lch];
                l2 += emb[(size_t)(bucket_off + s_pat[wid][pat*4+2]) * 64 + 48 + lch];
                l3 += emb[(size_t)(bucket_off + s_pat[wid][pat*4+3]) * 64 + 48 + lch];
            }
        }
        float gm_l = get_gamma(48 + lane);
        float bk = calc_base(48 + lane);
        raw_loc[0]=l0; raw_loc[1]=l1; raw_loc[2]=l2; raw_loc[3]=l3;
        pre_loc[0]=l0*gm_l+bk; pre_loc[1]=l1*gm_l+bk; pre_loc[2]=l2*gm_l+bk; pre_loc[3]=l3*gm_l+bk;
    }

    // Helper: Pairwise over 48d or 56d in Wave32 registers
    auto emit_pw = [&](float arr[2][4], float* dst, int stride, int off) {
        for (int r = 0; r < 4; ++r) {
            float h0 = fminf(fmaxf(arr[0][r], 0.0f), 1.0f);
            float h1 = fminf(fmaxf(arr[1][r], 0.0f), 1.0f);
            float hp = shfl_pair_hi(h0, h1, lane, SPLIT, IN_LO);
            if (lane < SPLIT) dst[r * stride + off + lane] = h0 * hp;
        }
    };
    // Helper: Cross-Pairwise CReLU(X[j]) * CReLU(Y[j+SPLIT]) for 4 directions
    auto emit_cross4 = [&](float x_arr[2][4], float y_arr[2][4], float* dst, int stride, int off) {
        for (int r = 0; r < 4; ++r) {
            float hx0 = fminf(fmaxf(x_arr[0][r], 0.0f), 1.0f);
            float hy0 = fminf(fmaxf(y_arr[0][r], 0.0f), 1.0f);
            float hy1 = fminf(fmaxf(y_arr[1][r], 0.0f), 1.0f);
            float hp = shfl_pair_hi(hy0, hy1, lane, SPLIT, IN_LO);
            if (lane < SPLIT) dst[r * stride + off + lane] = hx0 * hp;
        }
    };
    // Helper: Horz x Vert Cross (r=0,2: H[lo]*V[hi]; r=1,3: V[lo]*H[hi])
    auto emit_hv_cross = [&](float hv[2][2], float* dst, int stride, int off) {
        float hh0 = fminf(fmaxf(hv[0][0], 0.0f), 1.0f);
        float hh1 = fminf(fmaxf(hv[1][0], 0.0f), 1.0f);
        float hv0 = fminf(fmaxf(hv[0][1], 0.0f), 1.0f);
        float hv1 = fminf(fmaxf(hv[1][1], 0.0f), 1.0f);
        float v_hi = shfl_pair_hi(hv0, hv1, lane, SPLIT, IN_LO);
        float h_hi = shfl_pair_hi(hh0, hh1, lane, SPLIT, IN_LO);
        if (lane < SPLIT) {
            float c02 = hh0 * v_hi;
            float c13 = hv0 * h_hi;
            dst[0 * stride + off + lane] = c02;
            dst[1 * stride + off + lane] = c13;
            dst[2 * stride + off + lane] = c02;
            dst[3 * stride + off + lane] = c13;
        }
    };

    if constexpr (L.is_plan_b == 0) {
        emit_pw(preA, s_c4[wid], SPLIT, 0);
        emit_pw(preB, s_loc[wid], L.local_in, 0);
        if constexpr (L.local_dim == 8) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 4, 32);
                if ((lane & 7) < 4) s_loc[wid][r * L.local_in + 24 + (lane >> 3) * 4 + (lane & 3)] = h * hp;
            }
            emit_hv_cross(preHv, s_loc[wid], L.local_in, 40);
        } else {
            emit_hv_cross(preHv, s_loc[wid], L.local_in, 28);
        }
    } else {
        emit_pw(preA, s_c4[wid], SPLIT, 0);
        emit_pw(preB, s_c4[wid] + 4 * SPLIT, SPLIT, 0);
        if constexpr (ARCH_ID == 10) {
            emit_hv_cross(preHv, s_loc[wid], L.local_in, 0);
            emit_cross4(preE, preK, s_loc[wid], L.local_in, 28);
        } else {
            emit_pw(preDc, s_loc[wid], L.local_in, 0);
            float pw_dd[4];
            for (int r = 0; r < 4; ++r) {
                float h0 = fminf(fmaxf(preDd[0][r], 0.0f), 1.0f);
                float h1 = fminf(fmaxf(preDd[1][r], 0.0f), 1.0f);
                float hp = shfl_pair_hi(h0, h1, lane, SPLIT, IN_LO);
                pw_dd[r] = h0 * hp;
            }
            if (lane < SPLIT) {
                for (int r = 0; r < 4; ++r) s_loc[wid][r * L.local_in + 28 + lane] = 0.5f * (pw_dd[r] + pw_dd[(r + 3) & 3]);
            }
            emit_hv_cross(preHv, s_loc[wid], L.local_in, 56);
            emit_cross4(preE, preK, s_loc[wid], L.local_in, 84);
        }
    }
    __builtin_amdgcn_wave_barrier();

    // 4. Layer 2 + SCReLU + Output (handles both SECOND=16 and SECOND=32 cleanly!)
    float nn_out = 0.0f;
    float p2[4], h2[4];
    int j_out = (L.second == 16) ? (lane & 15) : lane;
    int r_start = (L.second == 16) ? ((lane >> 4) * 2) : 0;
    int r_cnt = (L.second == 16) ? 2 : 4;
    const float b2_j = g_head[L.off_b2 + j_out];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) p2[ri] = b2_j;

    for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
        const int blk_src_off = blk * 4 * SPLIT;
        const int blk_w2_off = L.off_w2_c4 + blk * 4 * SPLIT * L.second;
        for (int d = 0; d < 4; ++d) {
            if constexpr (ARCH_ID == 10) { if (blk == 1 && (d == 1 || d == 2)) continue; }
            const int w_base = blk_w2_off + d * SPLIT * L.second + j_out;
            for (int s = 0; s < SPLIT; ++s) {
                float w = g_head[w_base + s * L.second];
                if constexpr (L.second == 16) {
                    p2[0] += s_c4[wid][blk_src_off + ((d + r_start) & 3) * SPLIT + s] * w;
                    p2[1] += s_c4[wid][blk_src_off + ((d + r_start + 1) & 3) * SPLIT + s] * w;
                } else {
                    p2[0] += s_c4[wid][blk_src_off + ((d + 0) & 3) * SPLIT + s] * w;
                    p2[1] += s_c4[wid][blk_src_off + ((d + 1) & 3) * SPLIT + s] * w;
                    p2[2] += s_c4[wid][blk_src_off + ((d + 2) & 3) * SPLIT + s] * w;
                    p2[3] += s_c4[wid][blk_src_off + ((d + 3) & 3) * SPLIT + s] * w;
                }
            }
        }
    }
    for (int s = 0; s < L.local_in; ++s) {
        float w = g_head[L.off_w2_loc + s * L.second + j_out];
        if constexpr (L.second == 16) {
            p2[0] += s_loc[wid][(r_start + 0) * L.local_in + s] * w;
            p2[1] += s_loc[wid][(r_start + 1) * L.local_in + s] * w;
        } else {
            p2[0] += s_loc[wid][0 * L.local_in + s] * w;
            p2[1] += s_loc[wid][1 * L.local_in + s] * w;
            p2[2] += s_loc[wid][2 * L.local_in + s] * w;
            p2[3] += s_loc[wid][3 * L.local_in + s] * w;
        }
    }

    float h2_sum = 0.0f;
    for (int ri = 0; ri < r_cnt; ++ri) {
        h2[ri] = screlu2(p2[ri]);
        h2_sum += h2[ri];
    }
    const float out_w_j = g_head[L.off_out + j_out];
    nn_out = wave32_sum2(h2_sum * out_w_j) + g_head[L.off_bias];

    // 5. Error & Huber grad
    const float pred = add_pred + nn_out;
    const float err = pred - target;
    const float grad = fminf(fmaxf(err, -huber_delta), huber_delta);

    if (lane == 0) {
        float abs_e = fabsf(err);
        float hloss = (abs_e <= huber_delta) ? (0.5f * abs_e * abs_e) : (huber_delta * (abs_e - 0.5f * huber_delta));
        atomicAdd(&group_stats[gid * 4 + 0], abs_e);
        atomicAdd(&group_stats[gid * 4 + 1], hloss);
        atomicAdd(&group_stats[gid * 4 + 2], nn_out);
        atomicAdd(&group_stats[gid * 4 + 3], 1.0f);
        atomicAdd(&g_hgrad[L.off_bias], grad);
    }

    // 6. Backward through Output & L2
    float d2[4];
    float d2_sum = 0.0f;
    for (int ri = 0; ri < r_cnt; ++ri) {
        d2[ri] = screlu_grad2(p2[ri], grad * out_w_j);
        d2_sum += d2[ri];
        s_d2[wid][(r_start + ri) * L.second + j_out] = d2[ri];
    }
    float g_out_s = grad * h2_sum;
    float g_b2_s = d2_sum;
    if constexpr (L.second == 16) {
        g_out_s += __shfl_xor(g_out_s, 16, 32);
        g_b2_s += __shfl_xor(g_b2_s, 16, 32);
        if (lane < 16) {
            atomicAdd(&g_hgrad[L.off_out + j_out], g_out_s);
            atomicAdd(&g_hgrad[L.off_b2 + j_out], g_b2_s);
        }
    } else {
        atomicAdd(&g_hgrad[L.off_out + j_out], g_out_s);
        atomicAdd(&g_hgrad[L.off_b2 + j_out], g_b2_s);
    }

    for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
        const int blk_src_off = blk * 4 * SPLIT;
        const int blk_w2_off = L.off_w2_c4 + blk * 4 * SPLIT * L.second;
        for (int d = 0; d < 4; ++d) {
            if constexpr (ARCH_ID == 10) { if (blk == 1 && (d == 1 || d == 2)) continue; }
            const int w_base = blk_w2_off + d * SPLIT * L.second + j_out;
            for (int s = 0; s < SPLIT; ++s) {
                float gw = 0.0f;
                if constexpr (L.second == 16) {
                    gw = d2[0] * s_c4[wid][blk_src_off + ((d + r_start) & 3) * SPLIT + s]
                       + d2[1] * s_c4[wid][blk_src_off + ((d + r_start + 1) & 3) * SPLIT + s];
                    gw += __shfl_xor(gw, 16, 32);
                    if (lane < 16) atomicAdd(&g_hgrad[w_base + s * L.second], gw);
                } else {
                    gw = d2[0] * s_c4[wid][blk_src_off + ((d + 0) & 3) * SPLIT + s]
                       + d2[1] * s_c4[wid][blk_src_off + ((d + 1) & 3) * SPLIT + s]
                       + d2[2] * s_c4[wid][blk_src_off + ((d + 2) & 3) * SPLIT + s]
                       + d2[3] * s_c4[wid][blk_src_off + ((d + 3) & 3) * SPLIT + s];
                    atomicAdd(&g_hgrad[w_base + s * L.second], gw);
                }
            }
        }
    }
    for (int s = 0; s < L.local_in; ++s) {
        float gw = 0.0f;
        if constexpr (L.second == 16) {
            gw = d2[0] * s_loc[wid][(r_start + 0) * L.local_in + s]
               + d2[1] * s_loc[wid][(r_start + 1) * L.local_in + s];
            gw += __shfl_xor(gw, 16, 32);
            if (lane < 16) atomicAdd(&g_hgrad[L.off_w2_loc + s * L.second + j_out], gw);
        } else {
            gw = d2[0] * s_loc[wid][0 * L.local_in + s]
               + d2[1] * s_loc[wid][1 * L.local_in + s]
               + d2[2] * s_loc[wid][2 * L.local_in + s]
               + d2[3] * s_loc[wid][3 * L.local_in + s];
            atomicAdd(&g_hgrad[L.off_w2_loc + s * L.second + j_out], gw);
        }
    }
    if (lane < SKIP_DIM) atomicAdd(&g_hgrad[L.off_skip_w + lane], grad * s_skip_acc[wid][lane]);
    __builtin_amdgcn_wave_barrier();

    // Compute s_c4_g & s_loc_g
    for (int idx = lane; idx < C4_TOTAL; idx += 32) {
        int blk = idx / (4 * SPLIT);
        int rem = idx - blk * (4 * SPLIT);
        int sr = rem / SPLIT;
        int ss = rem - sr * SPLIT;
        int blk_w2_off = L.off_w2_c4 + blk * 4 * SPLIT * L.second;
        float sg = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int d = (sr - r) & 3;
            if constexpr (ARCH_ID == 10) { if (blk == 1 && (d == 1 || d == 2)) continue; }
            const float* w_row = g_head + blk_w2_off + (d * SPLIT + ss) * L.second;
            const float* d2_row = &s_d2[wid][r * L.second];
            #pragma unroll
            for (int jj = 0; jj < L.second; ++jj) sg += d2_row[jj] * w_row[jj];
        }
        s_c4_g[wid][idx] = sg;
    }
    for (int idx = lane; idx < LOC_TOTAL; idx += 32) {
        int r = idx / L.local_in;
        int ss = idx - r * L.local_in;
        const float* w_row = g_head + L.off_w2_loc + ss * L.second;
        const float* d2_row = &s_d2[wid][r * L.second];
        float sg = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < L.second; ++jj) sg += d2_row[jj] * w_row[jj];
        s_loc_g[wid][idx] = sg;
    }
    __builtin_amdgcn_wave_barrier();

    // 7. Backward through Pairwise & Cross-Interactions
    auto pw_bwd = [&](float arr[2][4], const float* src_g, int stride, int off, float out_d[2][4]) {
        for (int r = 0; r < 4; ++r) {
            float h0 = fminf(fmaxf(arr[0][r], 0.0f), 1.0f);
            float h1 = fminf(fmaxf(arr[1][r], 0.0f), 1.0f);
            float p_lo = shfl_pair_hi(h0, h1, lane, SPLIT, IN_LO);
            float p_hi0 = __shfl(h0, (lane - SPLIT) & 31, 32);
            float hp0 = (lane < SPLIT) ? p_lo : p_hi0;
            int pj0 = (lane < SPLIT) ? lane : (lane - SPLIT);
            out_d[0][r] = clip_grad2(arr[0][r], src_g[r * stride + off + pj0] * hp0);
            float hp1 = __shfl(h0, (lane + IN_LO) & 31, 32);
            int pj1 = (lane < PASS1_MAX) ? (lane + IN_LO) : 0;
            out_d[1][r] = (lane < PASS1_MAX) ? clip_grad2(arr[1][r], src_g[r * stride + off + pj1] * hp1) : 0.0f;
        }
    };
    auto cross4_bwd = [&](float x_arr[2][4], float y_arr[2][4], const float* src_g, int stride, int off, float dx[2][4], float dy[2][4]) {
        for (int r = 0; r < 4; ++r) {
            float hx0 = fminf(fmaxf(x_arr[0][r], 0.0f), 1.0f);
            float hy0 = fminf(fmaxf(y_arr[0][r], 0.0f), 1.0f);
            float hy1 = fminf(fmaxf(y_arr[1][r], 0.0f), 1.0f);
            float hy_p = shfl_pair_hi(hy0, hy1, lane, SPLIT, IN_LO);
            dx[0][r] = (lane < SPLIT) ? clip_grad2(x_arr[0][r], src_g[r * stride + off + lane] * hy_p) : 0.0f;
            dx[1][r] = 0.0f;
            float hx_p0 = __shfl(hx0, (lane - SPLIT) & 31, 32);
            dy[0][r] = (lane >= SPLIT) ? clip_grad2(y_arr[0][r], src_g[r * stride + off + (lane - SPLIT)] * hx_p0) : 0.0f;
            float hx_p1 = __shfl(hx0, (lane + IN_LO) & 31, 32);
            dy[1][r] = (lane < PASS1_MAX) ? clip_grad2(y_arr[1][r], src_g[r * stride + off + (lane + IN_LO)] * hx_p1) : 0.0f;
        }
    };
    auto hv_cross_bwd = [&](float hv[2][2], const float* src_g, int stride, int off, float dh[2], float dv[2]) {
        float hh0 = fminf(fmaxf(hv[0][0], 0.0f), 1.0f);
        float hh1 = fminf(fmaxf(hv[1][0], 0.0f), 1.0f);
        float hv0 = fminf(fmaxf(hv[0][1], 0.0f), 1.0f);
        float hv1 = fminf(fmaxf(hv[1][1], 0.0f), 1.0f);
        // Combined grads: g02 = src_g[0] + src_g[2] (for H[lo]*V[hi]), g13 = src_g[1] + src_g[3] (for V[lo]*H[hi])
        auto g02 = [&](int j) { return src_g[0 * stride + off + j] + src_g[2 * stride + off + j]; };
        auto g13 = [&](int j) { return src_g[1 * stride + off + j] + src_g[3 * stride + off + j]; };
        float v_hi = shfl_pair_hi(hv0, hv1, lane, SPLIT, IN_LO);
        float h_hi = shfl_pair_hi(hh0, hh1, lane, SPLIT, IN_LO);
        float v_lo0 = __shfl(hv0, (lane - SPLIT) & 31, 32);
        float h_lo0 = __shfl(hh0, (lane - SPLIT) & 31, 32);
        float v_lo1 = __shfl(hv0, (lane + IN_LO) & 31, 32);
        float h_lo1 = __shfl(hh0, (lane + IN_LO) & 31, 32);
        dh[0] = (lane < SPLIT)
            ? clip_grad2(hv[0][0], g02(lane) * v_hi)
            : clip_grad2(hv[0][0], g13(lane - SPLIT) * v_lo0);
        dh[1] = (lane < PASS1_MAX) ? clip_grad2(hv[1][0], g13(lane + IN_LO) * v_lo1) : 0.0f;
        dv[0] = (lane < SPLIT)
            ? clip_grad2(hv[0][1], g13(lane) * h_hi)
            : clip_grad2(hv[0][1], g02(lane - SPLIT) * h_lo0);
        dv[1] = (lane < PASS1_MAX) ? clip_grad2(hv[1][1], g02(lane + IN_LO) * h_lo1) : 0.0f;
    };

    auto scatter_emb = [&](int pat, int ch, float g0, float g1, float g2, float g3, bool mark_seen) {
        uint32_t idxs[4];
        uint8_t fls[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t raw = s_pat[wid][pat * 4 + r];
            if constexpr (L.is_plan_b == 1) { idxs[r] = mirror_idx[raw]; fls[r] = is_mir_flag[raw]; }
            else { idxs[r] = raw; }
        }
        float gs[4] = {g0, g1, g2, g3};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t st = bucket_off + idxs[r];
            if constexpr (L.is_plan_b == 1) {
                if (fls[r] == 1u) atomicAdd(&emb_grad[(size_t)st * 64 + (ch ^ 1)], gs[r]);
                else if (fls[r] == 2u) {
                    atomicAdd(&emb_grad[(size_t)st * 64 + ch], 0.5f * gs[r]);
                    atomicAdd(&emb_grad[(size_t)st * 64 + (ch ^ 1)], 0.5f * gs[r]);
                } else atomicAdd(&emb_grad[(size_t)st * 64 + ch], gs[r]);
            } else {
                atomicAdd(&emb_grad[(size_t)st * 64 + ch], gs[r]);
            }
            if (mark_seen) {
                bool dup = false;
                for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idxs[r]) dup = true;
                if (!dup) {
                    uint32_t cnt = 1u;
                    for (int nxt = r + 1; nxt < 4; ++nxt) if (idxs[nxt] == idxs[r]) cnt++;
                    if (emb_seen[st] < 1000000000u) atomicAdd(&emb_seen[st], cnt);
                    if (atomicAdd(&emb_hits[st], 1u) == 0u) {
                        uint32_t pos = atomicAdd(emb_touched_cnt, 1u);
                        if (pos < MAX_TOUCHED) emb_touched[pos] = st;
                    }
                }
            }
        }
    };

    auto add_b1_glob_grad = [&](int b1_idx, float dsum) {
        atomicAdd(&g_hgrad[L.off_b1 + b1_idx], dsum);
        #pragma unroll
        for (int g = 0; g < MAX_GLOB; ++g) {
            atomicAdd(&g_hgrad[L.off_w1_glob + g * L.n_b1_total + b1_idx], dsum * s_glob[wid][g]);
        }
    };

    if constexpr (L.is_plan_b == 0) {
        float dA[2][4], dB[2][4], dH[2], dV[2];
        pw_bwd(preA, s_c4_g[wid], SPLIT, 0, dA);
        pw_bwd(preB, s_loc_g[wid], L.local_in, 0, dB);
        int hv_off = (L.local_dim == 8) ? 40 : 28;
        hv_cross_bwd(preHv, s_loc_g[wid], L.local_in, hv_off, dH, dV);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int ch = lane + p * 32;
            if (ch < L.main_dim) {
                float gm_c = get_gamma(ch);
                float bsum = (dA[p][0]+dA[p][1]+dA[p][2]+dA[p][3])
                           + (dB[p][0]+dB[p][1]+dB[p][2]+dB[p][3]) + dH[p] + dV[p];
                add_b1_glob_grad(ch, bsum);
                if constexpr (L.use_film == 1) {
                    float gg = dA[p][0]*rawA[p][0] + dA[p][1]*rawA[p][1] + dA[p][2]*rawA[p][2] + dA[p][3]*rawA[p][3]
                             + dB[p][0]*rawB[p][0] + dB[p][1]*rawB[p][1] + dB[p][2]*rawB[p][2] + dB[p][3]*rawB[p][3]
                             + dH[p]*rawHv[p][0] + dV[p]*rawHv[p][1];
                    atomicAdd(&g_hgrad[L.off_gamma + ch], gg);
                }
                for (int pat = 0; pat < n_pat; ++pat) {
                    bool mark = (p == 0 && lane == 0);
                    float g0, g1, g2, g3;
                    if (c2_pat_slot[pat] == 0) {
                        g0 = (dA[p][0] + dB[p][0]); g1 = (dA[p][1] + dB[p][1]);
                        g2 = (dA[p][2] + dB[p][2]); g3 = (dA[p][3] + dB[p][3]);
                    } else {
                        g0 = (dA[p][0] - dB[p][0]); g1 = (dA[p][1] - dB[p][1]);
                        g2 = (dA[p][2] - dB[p][2]); g3 = (dA[p][3] - dB[p][3]);
                    }
                    if (pat < 4) {
                        g0 += 0.5f * dH[p]; g2 += 0.5f * dH[p];
                        g1 += 0.5f * dV[p]; g3 += 0.5f * dV[p];
                    }
                    scatter_emb(pat, ch, g0*gm_c, g1*gm_c, g2*gm_c, g3*gm_c, mark);
                }
            }
        }
        if constexpr (L.local_dim == 8) {
            int g4 = lane >> 3, lch = lane & 7, lpj = lane & 3;
            float gm_l = get_gamma(48 + lane);
            float dL[4];
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 4, 32);
                dL[r] = clip_grad2(pre_loc[r], s_loc_g[wid][r * L.local_in + 24 + g4 * 4 + lpj] * hp);
            }
            add_b1_glob_grad(48 + lane, dL[0]+dL[1]+dL[2]+dL[3]);
            if constexpr (L.use_film == 1) {
                float gg = dL[0]*raw_loc[0] + dL[1]*raw_loc[1] + dL[2]*raw_loc[2] + dL[3]*raw_loc[3];
                atomicAdd(&g_hgrad[L.off_gamma + 48 + lane], gg);
            }
            for (int pat = 0; pat < n_pat; ++pat) {
                if (c2_pat_grp4[pat] == g4) {
                    scatter_emb(pat, 48 + lch, dL[0]*gm_l, dL[1]*gm_l, dL[2]*gm_l, dL[3]*gm_l, false);
                }
            }
        }
    } else {
        // Plan B backward
        float dA[2][4], dB[2][4], dDc[2][4], dDd[2][4], dH[2], dV[2], dE[2][4], dK[2][4];
        pw_bwd(preA, s_c4_g[wid], SPLIT, 0, dA);
        pw_bwd(preB, s_c4_g[wid] + 4 * SPLIT, SPLIT, 0, dB);
        if constexpr (ARCH_ID == 10) {
            for (int p = 0; p < 2; ++p) for (int r = 0; r < 4; ++r) { dDc[p][r] = 0.0f; dDd[p][r] = 0.0f; }
            hv_cross_bwd(preHv, s_loc_g[wid], L.local_in, 0, dH, dV);
            cross4_bwd(preE, preK, s_loc_g[wid], L.local_in, 28, dE, dK);
        } else {
            pw_bwd(preDc, s_loc_g[wid], L.local_in, 0, dDc);
            float dd_g[4];
            if (lane < SPLIT) {
                for (int r = 0; r < 4; ++r) {
                    dd_g[r] = 0.5f * (s_loc_g[wid][r * L.local_in + 28 + lane]
                                    + s_loc_g[wid][((r + 1) & 3) * L.local_in + 28 + lane]);
                }
            }
            __builtin_amdgcn_wave_barrier();
            if (lane < SPLIT) {
                for (int r = 0; r < 4; ++r) s_loc_g[wid][r * L.local_in + 28 + lane] = dd_g[r];
            }
            __builtin_amdgcn_wave_barrier();
            pw_bwd(preDd, s_loc_g[wid], L.local_in, 28, dDd);
            hv_cross_bwd(preHv, s_loc_g[wid], L.local_in, 56, dH, dV);
            cross4_bwd(preE, preK, s_loc_g[wid], L.local_in, 84, dE, dK);
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int ch = lane + p * 32;
            if (ch < L.main_dim) {
                float gm_c = get_gamma(ch);
                float gm_d = get_gamma(L.main_dim + ch);
                float bc_sum = (dA[p][0]+dA[p][1]+dA[p][2]+dA[p][3])
                             + (dDc[p][0]+dDc[p][1]+dDc[p][2]+dDc[p][3])
                             + (dE[p][0]+dE[p][1]+dE[p][2]+dE[p][3]) + dH[p] + dV[p];
                float bd_sum = (dB[p][0]+dB[p][1]+dB[p][2]+dB[p][3])
                             + (dDd[p][0]+dDd[p][1]+dDd[p][2]+dDd[p][3])
                             + (dK[p][0]+dK[p][1]+dK[p][2]+dK[p][3]);
                add_b1_glob_grad(ch, bc_sum);
                add_b1_glob_grad(L.main_dim + ch, bd_sum);
                if constexpr (L.use_film == 1) {
                    float gg_c = dA[p][0]*rawA[p][0]+dA[p][1]*rawA[p][1]+dA[p][2]*rawA[p][2]+dA[p][3]*rawA[p][3]
                               + dDc[p][0]*rawDc[p][0]+dDc[p][1]*rawDc[p][1]+dDc[p][2]*rawDc[p][2]+dDc[p][3]*rawDc[p][3]
                               + dE[p][0]*rawE[p][0]+dE[p][1]*rawE[p][1]+dE[p][2]*rawE[p][2]+dE[p][3]*rawE[p][3]
                               + dH[p]*rawHv[p][0] + dV[p]*rawHv[p][1];
                    float gg_d = dB[p][0]*rawB[p][0]+dB[p][1]*rawB[p][1]+dB[p][2]*rawB[p][2]+dB[p][3]*rawB[p][3]
                               + dDd[p][0]*rawDd[p][0]+dDd[p][1]*rawDd[p][1]+dDd[p][2]*rawDd[p][2]+dDd[p][3]*rawDd[p][3]
                               + dK[p][0]*rawK[p][0]+dK[p][1]*rawK[p][1]+dK[p][2]*rawK[p][2]+dK[p][3]*rawK[p][3];
                    atomicAdd(&g_hgrad[L.off_gamma + ch], gg_c);
                    atomicAdd(&g_hgrad[L.off_gamma + L.main_dim + ch], gg_d);
                }
                // Adjoint of rawK[r] = 0.5*(d_b[r] + d_b[(r+3)&3]) -> d(d_b[r]) += 0.5*(dK[r] + dK[(r+1)&3])
                float dk_b0 = 0.5f * (dK[p][0] + dK[p][1]);
                float dk_b1 = 0.5f * (dK[p][1] + dK[p][2]);
                float dk_b2 = 0.5f * (dK[p][2] + dK[p][3]);
                float dk_b3 = 0.5f * (dK[p][3] + dK[p][0]);
                for (int pat = 0; pat < n_pat; ++pat) {
                    bool mark = (p == 0 && lane == 0);
                    uint8_t sl = c2_pat_slot[pat];
                    if (sl == 0) {
                        scatter_emb(pat, ch,
                            (dA[p][0]-dDc[p][0]+0.5f*dH[p])*gm_c,
                            (dA[p][1]-dDc[p][1]+0.5f*dV[p])*gm_c,
                            (dA[p][2]-dDc[p][2]+0.5f*dH[p])*gm_c,
                            (dA[p][3]-dDc[p][3]+0.5f*dV[p])*gm_c, mark);
                    } else if (sl == 1) {
                        scatter_emb(pat, ch,
                            (dA[p][0]+dDc[p][0]+dE[p][0])*gm_c,
                            (dA[p][1]+dDc[p][1]+dE[p][1])*gm_c,
                            (dA[p][2]+dDc[p][2]+dE[p][2])*gm_c,
                            (dA[p][3]+dDc[p][3]+dE[p][3])*gm_c, mark);
                    } else if (sl == 2) {
                        scatter_emb(pat, ch,
                            (dB[p][0]-dDd[p][0])*gm_d,
                            (dB[p][1]-dDd[p][1])*gm_d,
                            (dB[p][2]-dDd[p][2])*gm_d,
                            (dB[p][3]-dDd[p][3])*gm_d, mark);
                    } else {
                        scatter_emb(pat, ch,
                            (dB[p][0]+dDd[p][0]+dk_b0)*gm_d,
                            (dB[p][1]+dDd[p][1]+dk_b1)*gm_d,
                            (dB[p][2]+dDd[p][2]+dk_b2)*gm_d,
                            (dB[p][3]+dDd[p][3]+dk_b3)*gm_d, mark);
                    }
                }
            }
        }
    }

    // 8. Skip emb grad + mob + bias
    if (lane < SKIP_DIM) {
        float sg = grad * g_head[L.off_skip_w + lane];
        for (int pat = 0; pat < n_pat; ++pat) {
            int r_end = (L.is_plan_b && pat == 11) ? 2 : 4;
            for (int r = 0; r < r_end; ++r) {
                uint32_t raw = s_pat[wid][pat * 4 + r];
                uint32_t st = L.is_plan_b ? mirror_idx[raw] : raw;
                atomicAdd(&emb_grad[(size_t)(bucket_off + st) * 64 + 56 + lane], sg);
            }
        }
    }
    if (lane == 8) {
        uint32_t mslot = phase * MOB_COUNT + s_mob[wid];
        atomicAdd(&mob_grad[mslot], grad);
        atomicAdd(&mob_g2[mslot], grad * grad);
        atomicAdd(&mob_hits[mslot], 1u);
    } else if (lane == 9) {
        atomicAdd(&bias_grad[phase], grad);
        atomicAdd(&bias_g2[phase], grad * grad);
        atomicAdd(&bias_hits[phase], 1u);
    }
}

__global__ void __launch_bounds__(64, 8) plan_ab2_update_emb_adamw_kernel(
    uint32_t weight_count,
    float emb_decay,
    float emb_clip,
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
    const float B1 = 0.9f, B2 = 0.999f;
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
        size_t off = (size_t)state * 64 + k;
        float gj = emb_grad[off] / (float)hits;
        float m = B1 * emb_m[off] + (1.0f - B1) * gj;
        float v = B2 * emb_v[off] + (1.0f - B2) * gj * gj;
        float step = (m / c1) / (sqrtf(v / c2) + 1e-8f);
        float e = emb[off] * decay_mul - lr * step;
        // Skip channels (56..63) stay in [-1, 1] (scale 128), main channels clip to [-emb_clip, emb_clip]
        float cl = (k >= 56) ? 1.0f : emb_clip;
        emb[off] = fminf(fmaxf(e, -cl), cl);
        emb_m[off] = m;
        emb_v[off] = v;
        emb_grad[off] = 0.0f;
        __syncthreads();
        if (k == 0) {
            emb_step[state] = step_n;
            emb_hits[state] = 0u;
        }
    }
}

__device__ void enforce_d4_head2(float* h, const Layout2& L) {
    // 1. W1_glob, b1, gamma: tie (2k, 2k+1)
    for (int i = threadIdx.x; i < L.off_w2_c4; i += blockDim.x) {
        if ((i & 1) == 0) {
            float avg = 0.5f * (h[i] + h[i + 1]);
            h[i] = avg; h[i + 1] = avg;
        }
    }
    // 2. W2_c4: blk=0 Card ((4-d)&3, s^1, j^1), blk=1 Diag (3-d, s^1, j^1)
    int w2_blk = 4 * L.main_pw * L.second;
    for (int idx = threadIdx.x; idx < L.n_c4_blocks * w2_blk; idx += blockDim.x) {
        int blk = idx / w2_blk;
        int rem = idx - blk * w2_blk;
        int d = rem / (L.main_pw * L.second);
        int rem2 = rem - d * (L.main_pw * L.second);
        int s = rem2 / L.second;
        int j = rem2 - s * L.second;
        int md = (blk == 0) ? ((4 - d) & 3) : (3 - d);
        int midx = blk * w2_blk + (md * L.main_pw + (s ^ 1)) * L.second + (j ^ 1);
        if (idx < midx) {
            float avg = 0.5f * (h[L.off_w2_c4 + idx] + h[L.off_w2_c4 + midx]);
            h[L.off_w2_c4 + idx] = avg; h[L.off_w2_c4 + midx] = avg;
        }
    }
    // 3. W2_loc: ALL 112 inputs obey (s^1, j^1) under H!
    for (int idx = threadIdx.x; idx < L.local_in * L.second; idx += blockDim.x) {
        int s = idx / L.second;
        int j = idx - s * L.second;
        int midx = (s ^ 1) * L.second + (j ^ 1);
        if (idx < midx) {
            float avg = 0.5f * (h[L.off_w2_loc + idx] + h[L.off_w2_loc + midx]);
            h[L.off_w2_loc + idx] = avg; h[L.off_w2_loc + midx] = avg;
        }
    }
    // 4. b2 & out: tie (2j, 2j+1)
    if (threadIdx.x < L.second / 2) {
        int j2 = threadIdx.x * 2;
        float ab = 0.5f * (h[L.off_b2 + j2] + h[L.off_b2 + j2 + 1]);
        h[L.off_b2 + j2] = ab; h[L.off_b2 + j2 + 1] = ab;
        float ao = 0.5f * (h[L.off_out + j2] + h[L.off_out + j2 + 1]);
        h[L.off_out + j2] = ao; h[L.off_out + j2 + 1] = ao;
    }
}

__global__ void plan_ab2_update_heads_kernel(
    int arch_id,
    int num_groups,
    int chunk_start,
    int chunk_size,
    float dense_decay,
    float l2,
    const GroupMeta* __restrict__ groups,
    float* __restrict__ heads,
    float* __restrict__ head_m,
    float* __restrict__ head_v,
    uint64_t* __restrict__ head_step,
    float* __restrict__ head_grad,
    float* __restrict__ group_stats,
    double* __restrict__ metrics,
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
    uint32_t* __restrict__ emb_touched_cnt
) {
    const Layout2 L = make_layout2(arch_id);
    int gid = blockIdx.x;
    if (gid == 0 && threadIdx.x == 0) *emb_touched_cnt = 0u;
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
    const float B1 = 0.9f, B2 = 0.999f;
    float c1 = 1.0f - powf(B1, (float)step_n);
    float c2 = 1.0f - powf(B2, (float)step_n);

    float* h = heads + (size_t)phase * L.head_len;
    float* hm = head_m + (size_t)phase * L.head_len;
    float* hv = head_v + (size_t)phase * L.head_len;
    float* hg = head_grad + (size_t)gid * L.head_len;

    for (int i = threadIdx.x; i < L.head_len; i += blockDim.x) {
        float w = h[i];
        bool has_decay = (i < L.off_b1) || (i >= L.off_w2_c4 && i < L.off_b2) || (i >= L.off_out && i < L.off_bias);
        if (has_decay) w *= (1.0f - dlr * dense_decay);
        float g = hg[i] * inv_len;
        hg[i] = 0.0f;
        float m = B1 * hm[i] + (1.0f - B1) * g;
        float v = B2 * hv[i] + (1.0f - B2) * g * g;
        hm[i] = m; hv[i] = v;
        w -= dlr * (m / c1) / (sqrtf(v / c2) + 1e-8f);
        if (i < L.off_b1) w = fminf(fmaxf(w, -127.0f / 64.0f), 127.0f / 64.0f);
        else if (i >= L.off_gamma && i < L.off_w2_c4) w = fminf(fmaxf(w, -4.0f), 4.0f);
        else if (i < L.off_out) w = fminf(fmaxf(w, -15.0f), 15.0f);
        h[i] = w;
    }
    __syncthreads();
    if (L.is_plan_b) {
        enforce_d4_head2(h, L);
        __syncthreads();
    }

    if (threadIdx.x < MOB_COUNT) {
        uint32_t mslot = phase * MOB_COUNT + threadIdx.x;
        uint32_t hits = mob_hits[mslot];
        if (hits > 0u) {
            float w = mob_w[mslot], gs = mob_grad[mslot], g2 = mob_g2[mslot], hf = (float)hits;
            float g_eff = gs + hf * l2 * w;
            float sq = mob_sq[mslot] + g2 + 2.0f * l2 * w * gs + hf * l2 * l2 * w * w;
            mob_sq[mslot] = sq;
            mob_w[mslot] = w - llr * g_eff / (sqrtf(sq) + 1e-8f);
            if (mob_seen[mslot] < 1000000000u) mob_seen[mslot] += hits;
            mob_grad[mslot] = 0.0f; mob_g2[mslot] = 0.0f; mob_hits[mslot] = 0u;
        }
    }
    if (threadIdx.x == 0) {
        head_step[phase] = step_n;
        float st0 = group_stats[gid * 4 + 0], st1 = group_stats[gid * 4 + 1], st3 = group_stats[gid * 4 + 3];
        group_stats[gid * 4 + 0] = 0; group_stats[gid * 4 + 1] = 0; group_stats[gid * 4 + 2] = 0; group_stats[gid * 4 + 3] = 0;
        atomicAdd(&metrics[0], (double)st0);
        atomicAdd(&metrics[1], (double)st1);
        atomicAdd(&metrics[2], (double)st3);
        uint32_t hits = bias_hits[phase];
        if (hits > 0u) {
            float w = bias_w[phase], gs = bias_grad[phase], g2 = bias_g2[phase], hf = (float)hits;
            float g_eff = gs + hf * l2 * w;
            float sq = bias_sq[phase] + g2 + 2.0f * l2 * w * gs + hf * l2 * l2 * w * w;
            bias_sq[phase] = sq;
            bias_w[phase] = w - llr * g_eff / (sqrtf(sq) + 1e-8f);
            if (bias_seen[phase] < 1000000000u) bias_seen[phase] += hits;
            bias_grad[phase] = 0.0f; bias_g2[phase] = 0.0f; bias_hits[phase] = 0u;
        }
    }
}

template<int ARCH_ID>
__global__ void __launch_bounds__(128, 2) plan_ab2_eval_kernel(
    int n,
    uint32_t phase,
    uint32_t weight_count,
    int quant_q8,
    const RawRecord* __restrict__ records,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ out_preds
) {
    constexpr Layout2 L = make_layout2(ARCH_ID);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int rec_idx = blockIdx.x * B_WG + wid;
    if (rec_idx >= n) return;

    const uint32_t bucket = phase_to_bucket(phase, L.n_buckets);
    const uint32_t bucket_off = bucket * weight_count;
    const float* __restrict__ g_head = heads + (size_t)phase * L.head_len;

    constexpr int C4_TOTAL = L.n_c4_blocks * 4 * L.main_pw;
    constexpr int LOC_TOTAL = L.local_in * 4;
    __shared__ uint32_t s_pat[B_WG][MAX_FEAT];
    __shared__ float s_glob[B_WG][MAX_GLOB];
    __shared__ uint32_t s_mob[B_WG];
    __shared__ float s_c4[B_WG][C4_TOTAL];
    __shared__ float s_loc[B_WG][LOC_TOTAL];

    const RawRecord rec = records[rec_idx];
    const int n_pat = c2_n_patterns;
    const int n_feat = c2_n_features;
    for (int f = lane; f < n_feat; f += 32) s_pat[wid][f] = extract_feat2(rec.player, rec.opponent, f >> 2, f & 3);
    if (lane == 0) compute_globals2(rec.player, rec.opponent, s_mob[wid], s_glob[wid]);
    __builtin_amdgcn_wave_barrier();

    auto q_emb = [&](uint32_t raw, int ch) -> float {
        return quant_q8
            ? load_emb2_q(emb, bucket_off, raw, ch, L.is_plan_b == 1, L.emb_clip, L.emb_qscale, mirror_idx, is_mir_flag)
            : load_emb2(emb, bucket_off, raw, ch, L.is_plan_b == 1, mirror_idx, is_mir_flag);
    };
    auto q_pw = [&](float prod) -> float {
        if (!quant_q8) return prod;
        float q = rintf(prod * 256.0f);
        if (q > 255.0f) q = 255.0f;
        return q * (1.0f / 256.0f);
    };
    auto calc_base = [&](int b1_idx) -> float {
        float b = g_head[L.off_b1 + b1_idx];
        #pragma unroll
        for (int g = 0; g < MAX_GLOB; ++g) b += s_glob[wid][g] * g_head[L.off_w1_glob + g * L.n_b1_total + b1_idx];
        return b;
    };
    auto get_gamma = [&](int idx) -> float {
        if constexpr (L.use_film == 1) return g_head[L.off_gamma + idx];
        else return 1.0f;
    };

    float sp = 0.0f;
    if (lane < SKIP_DIM) {
        float sa = 0.0f;
        for (int pat = 0; pat < n_pat; ++pat) {
            int r_end = (L.is_plan_b && pat == 11) ? 2 : 4;
            for (int r = 0; r < r_end; ++r) {
                uint32_t raw = s_pat[wid][pat * 4 + r];
                uint32_t st = L.is_plan_b ? mirror_idx[raw] : raw;
                float v = emb[(size_t)(bucket_off + st) * 64 + 56 + lane];
                if (quant_q8) v = fminf(fmaxf(rintf(fminf(fmaxf(v, -1.0f), 1.0f) * 128.0f), -127.0f), 127.0f) * (1.0f / 128.0f);
                sa += v;
            }
        }
        sp = sa * g_head[L.off_skip_w + lane];
    } else if (lane == 8) {
        float mw = mob_w[phase * MOB_COUNT + s_mob[wid]], bw = bias_w[phase];
        if (quant_q8) { mw = rintf(mw * 128.0f) * (1.0f / 128.0f); bw = rintf(bw * 128.0f) * (1.0f / 128.0f); }
        sp = mw + bw;
    }
    const float add_pred = wave32_sum2(sp);

    constexpr int SPLIT = L.main_pw;
    constexpr int IN_LO = 32 - SPLIT;
    float preA[2][4], preB[2][4], preHv[2][2], pre_loc[4];
    float preDc[2][4], preDd[2][4], preE[2][4], preK[2][4];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int ch = lane + p * 32;
        if (ch < L.main_dim) {
            if constexpr (L.is_plan_b == 0) {
                float a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0, r0=0,r1=0,r2=0,r3=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    if (c2_pat_slot[pat] == 0) { a0+=v0; a1+=v1; a2+=v2; a3+=v3; }
                    else { b0+=v0; b1+=v1; b2+=v2; b3+=v3; }
                    if (pat < 4) { r0+=v0; r1+=v1; r2+=v2; r3+=v3; }
                }
                float gm_c = get_gamma(ch), bk = calc_base(ch);
                preA[p][0]=(a0+b0)*gm_c+bk; preA[p][1]=(a1+b1)*gm_c+bk; preA[p][2]=(a2+b2)*gm_c+bk; preA[p][3]=(a3+b3)*gm_c+bk;
                preB[p][0]=(a0-b0)*gm_c+bk; preB[p][1]=(a1-b1)*gm_c+bk; preB[p][2]=(a2-b2)*gm_c+bk; preB[p][3]=(a3-b3)*gm_c+bk;
                preHv[p][0]=0.5f*(r0+r2)*gm_c+bk; preHv[p][1]=0.5f*(r1+r3)*gm_c+bk;
            } else {
                float c0a=0,c1a=0,c2a=0,c3a=0, c0b=0,c1b=0,c2b=0,c3b=0;
                float d0a=0,d1a=0,d2a=0,d3a=0, d0b=0,d1b=0,d2b=0,d3b=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    uint8_t sl = c2_pat_slot[pat];
                    if (sl == 0) { c0a+=v0; c1a+=v1; c2a+=v2; c3a+=v3; }
                    else if (sl == 1) { c0b+=v0; c1b+=v1; c2b+=v2; c3b+=v3; }
                    else if (sl == 2) { d0a+=v0; d1a+=v1; d2a+=v2; d3a+=v3; }
                    else { d0b+=v0; d1b+=v1; d2b+=v2; d3b+=v3; }
                }
                float gm_c = get_gamma(ch), gm_d = get_gamma(L.main_dim + ch);
                float bk_c = calc_base(ch), bk_d = calc_base(L.main_dim + ch);
                preA[p][0]=(c0a+c0b)*gm_c+bk_c; preA[p][1]=(c1a+c1b)*gm_c+bk_c; preA[p][2]=(c2a+c2b)*gm_c+bk_c; preA[p][3]=(c3a+c3b)*gm_c+bk_c;
                preB[p][0]=(d0a+d0b)*gm_d+bk_d; preB[p][1]=(d1a+d1b)*gm_d+bk_d; preB[p][2]=(d2a+d2b)*gm_d+bk_d; preB[p][3]=(d3a+d3b)*gm_d+bk_d;
                preDc[p][0]=(c0b-c0a)*gm_c+bk_c; preDc[p][1]=(c1b-c1a)*gm_c+bk_c; preDc[p][2]=(c2b-c2a)*gm_c+bk_c; preDc[p][3]=(c3b-c3a)*gm_c+bk_c;
                preDd[p][0]=(d0b-d0a)*gm_d+bk_d; preDd[p][1]=(d1b-d1a)*gm_d+bk_d; preDd[p][2]=(d2b-d2a)*gm_d+bk_d; preDd[p][3]=(d3b-d3a)*gm_d+bk_d;
                preHv[p][0]=0.5f*(c0a+c2a)*gm_c+bk_c; preHv[p][1]=0.5f*(c1a+c3a)*gm_c+bk_c;
                preE[p][0]=c0b*gm_c+bk_c; preE[p][1]=c1b*gm_c+bk_c; preE[p][2]=c2b*gm_c+bk_c; preE[p][3]=c3b*gm_c+bk_c;
                preK[p][0]=0.5f*(d0b+d3b)*gm_d+bk_d; preK[p][1]=0.5f*(d1b+d0b)*gm_d+bk_d;
                preK[p][2]=0.5f*(d2b+d1b)*gm_d+bk_d; preK[p][3]=0.5f*(d3b+d2b)*gm_d+bk_d;
            }
        }
    }
    if constexpr (L.local_dim == 8) {
        int g4 = lane >> 3, lch = lane & 7;
        float l0=0,l1=0,l2=0,l3=0;
        for (int pat = 0; pat < n_pat; ++pat) {
            if (c2_pat_grp4[pat] == g4) {
                l0+=q_emb(s_pat[wid][pat*4+0], 48+lch); l1+=q_emb(s_pat[wid][pat*4+1], 48+lch);
                l2+=q_emb(s_pat[wid][pat*4+2], 48+lch); l3+=q_emb(s_pat[wid][pat*4+3], 48+lch);
            }
        }
        float gm_l = get_gamma(48 + lane), bk = calc_base(48 + lane);
        pre_loc[0]=l0*gm_l+bk; pre_loc[1]=l1*gm_l+bk; pre_loc[2]=l2*gm_l+bk; pre_loc[3]=l3*gm_l+bk;
    }

    auto emit_pw_q = [&](float arr[2][4], float* dst, int stride, int off) {
        for (int r = 0; r < 4; ++r) {
            float h0 = fminf(fmaxf(arr[0][r], 0.0f), 1.0f);
            float h1 = fminf(fmaxf(arr[1][r], 0.0f), 1.0f);
            float hp = shfl_pair_hi(h0, h1, lane, SPLIT, IN_LO);
            if (lane < SPLIT) dst[r * stride + off + lane] = q_pw(h0 * hp);
        }
    };
    auto emit_cross4_q = [&](float x_arr[2][4], float y_arr[2][4], float* dst, int stride, int off) {
        for (int r = 0; r < 4; ++r) {
            float hx0 = fminf(fmaxf(x_arr[0][r], 0.0f), 1.0f);
            float hy0 = fminf(fmaxf(y_arr[0][r], 0.0f), 1.0f);
            float hy1 = fminf(fmaxf(y_arr[1][r], 0.0f), 1.0f);
            float hp = shfl_pair_hi(hy0, hy1, lane, SPLIT, IN_LO);
            if (lane < SPLIT) dst[r * stride + off + lane] = q_pw(hx0 * hp);
        }
    };
    auto emit_hv_q = [&](float hv[2][2], float* dst, int stride, int off) {
        float hh0 = fminf(fmaxf(hv[0][0], 0.0f), 1.0f), hh1 = fminf(fmaxf(hv[1][0], 0.0f), 1.0f);
        float hv0 = fminf(fmaxf(hv[0][1], 0.0f), 1.0f), hv1 = fminf(fmaxf(hv[1][1], 0.0f), 1.0f);
        float v_hi = shfl_pair_hi(hv0, hv1, lane, SPLIT, IN_LO);
        float h_hi = shfl_pair_hi(hh0, hh1, lane, SPLIT, IN_LO);
        if (lane < SPLIT) {
            float c02 = q_pw(hh0 * v_hi), c13 = q_pw(hv0 * h_hi);
            dst[0*stride+off+lane]=c02; dst[1*stride+off+lane]=c13; dst[2*stride+off+lane]=c02; dst[3*stride+off+lane]=c13;
        }
    };

    if constexpr (L.is_plan_b == 0) {
        emit_pw_q(preA, s_c4[wid], SPLIT, 0);
        emit_pw_q(preB, s_loc[wid], L.local_in, 0);
        if constexpr (L.local_dim == 8) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 4, 32);
                if ((lane & 7) < 4) s_loc[wid][r * L.local_in + 24 + (lane >> 3) * 4 + (lane & 3)] = q_pw(h * hp);
            }
            emit_hv_q(preHv, s_loc[wid], L.local_in, 40);
        } else {
            emit_hv_q(preHv, s_loc[wid], L.local_in, 28);
        }
    } else {
        emit_pw_q(preA, s_c4[wid], SPLIT, 0);
        emit_pw_q(preB, s_c4[wid] + 4 * SPLIT, SPLIT, 0);
        if constexpr (ARCH_ID == 10) {
            emit_hv_q(preHv, s_loc[wid], L.local_in, 0);
            emit_cross4_q(preE, preK, s_loc[wid], L.local_in, 28);
        } else {
            emit_pw_q(preDc, s_loc[wid], L.local_in, 0);
            float pw_dd[4];
            for (int r = 0; r < 4; ++r) {
                float h0 = fminf(fmaxf(preDd[0][r], 0.0f), 1.0f), h1 = fminf(fmaxf(preDd[1][r], 0.0f), 1.0f);
                float hp = shfl_pair_hi(h0, h1, lane, SPLIT, IN_LO);
                pw_dd[r] = q_pw(h0 * hp);
            }
            if (lane < SPLIT) {
                for (int r = 0; r < 4; ++r) s_loc[wid][r * L.local_in + 28 + lane] = 0.5f * (pw_dd[r] + pw_dd[(r + 3) & 3]);
            }
            emit_hv_q(preHv, s_loc[wid], L.local_in, 56);
            emit_cross4_q(preE, preK, s_loc[wid], L.local_in, 84);
        }
    }
    __builtin_amdgcn_wave_barrier();

    int j_out = (L.second == 16) ? (lane & 15) : lane;
    int r_start = (L.second == 16) ? ((lane >> 4) * 2) : 0;
    int r_cnt = (L.second == 16) ? 2 : 4;
    const float b2_j = g_head[L.off_b2 + j_out];
    float p2[4] = {b2_j, b2_j, b2_j, b2_j};

    for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
        const int blk_src_off = blk * 4 * SPLIT;
        const int blk_w2_off = L.off_w2_c4 + blk * 4 * SPLIT * L.second;
        for (int d = 0; d < 4; ++d) {
            if constexpr (ARCH_ID == 10) { if (blk == 1 && (d == 1 || d == 2)) continue; }
            const int w_base = blk_w2_off + d * SPLIT * L.second + j_out;
            for (int s = 0; s < SPLIT; ++s) {
                float w = g_head[w_base + s * L.second];
                if constexpr (L.second == 16) {
                    p2[0] += s_c4[wid][blk_src_off + ((d + r_start) & 3) * SPLIT + s] * w;
                    p2[1] += s_c4[wid][blk_src_off + ((d + r_start + 1) & 3) * SPLIT + s] * w;
                } else {
                    p2[0] += s_c4[wid][blk_src_off + ((d + 0) & 3) * SPLIT + s] * w;
                    p2[1] += s_c4[wid][blk_src_off + ((d + 1) & 3) * SPLIT + s] * w;
                    p2[2] += s_c4[wid][blk_src_off + ((d + 2) & 3) * SPLIT + s] * w;
                    p2[3] += s_c4[wid][blk_src_off + ((d + 3) & 3) * SPLIT + s] * w;
                }
            }
        }
    }
    for (int s = 0; s < L.local_in; ++s) {
        float w = g_head[L.off_w2_loc + s * L.second + j_out];
        if constexpr (L.second == 16) {
            p2[0] += s_loc[wid][(r_start + 0) * L.local_in + s] * w;
            p2[1] += s_loc[wid][(r_start + 1) * L.local_in + s] * w;
        } else {
            p2[0] += s_loc[wid][0 * L.local_in + s] * w;
            p2[1] += s_loc[wid][1 * L.local_in + s] * w;
            p2[2] += s_loc[wid][2 * L.local_in + s] * w;
            p2[3] += s_loc[wid][3 * L.local_in + s] * w;
        }
    }
    float h2_sum = 0.0f;
    for (int ri = 0; ri < r_cnt; ++ri) h2_sum += screlu2(p2[ri]);
    const float nn_out = wave32_sum2(h2_sum * g_head[L.off_out + j_out]) + g_head[L.off_bias];
    if (lane == 0) out_preds[rec_idx] = add_pred + nn_out;
}

__global__ void plan_ab2_apply_bias_deltas_kernel(float* bias_w, const float* deltas) {
    int p = threadIdx.x;
    if (p < PHASE_COUNT) bias_w[p] -= deltas[p];
}

extern "C" {

int plan_ab2_head_len(int arch_id) { return make_layout2(arch_id).head_len; }
int plan_ab2_n_buckets(int arch_id) { return make_layout2(arch_id).n_buckets; }

int plan_ab2_upload_tables(
    int n_patterns, int n_features,
    const uint8_t* pat_nsq, const uint8_t* pat_coords, const uint32_t* pat_offsets,
    const uint8_t* pat_slot, const uint8_t* pat_grp4, const uint8_t* edge_stab
) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_n_patterns), &n_patterns, sizeof(int)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_n_features), &n_features, sizeof(int)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_pat_nsq), pat_nsq, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_pat_coords), pat_coords, n_patterns * DIRS * MAX_PAT_SQ));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_pat_offsets), pat_offsets, n_patterns * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_pat_slot), pat_slot, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_pat_grp4), pat_grp4, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c2_edge_stab), edge_stab, 65536));
    return 0;
}

PlanAB2State* plan_ab2_create(
    int arch_id, uint32_t weight_count, uint32_t block_cap, uint32_t batch_size,
    float emb_decay, float dense_decay, float lin_l2, float huber_delta,
    const uint32_t* h_mirror_idx, const uint8_t* h_is_mir_flag,
    const float* h_init_emb, const float* h_init_heads, const float* h_init_bias
) {
    PlanAB2State* s = new PlanAB2State();
    memset(s, 0, sizeof(PlanAB2State));
    s->arch_id = arch_id;
    s->L = make_layout2(arch_id);
    s->weight_count = weight_count;
    s->block_cap = block_cap;
    s->batch_size = batch_size;
    s->emb_decay = emb_decay;
    s->dense_decay = dense_decay;
    s->lin_l2 = lin_l2;
    s->huber_delta = huber_delta;

    size_t emb_states = (size_t)s->L.n_buckets * weight_count;
    size_t emb_floats = emb_states * 64;
    size_t mob_slots = (size_t)PHASE_COUNT * MOB_COUNT;
    size_t head_floats = (size_t)PHASE_COUNT * s->L.head_len;

    auto alloc_zero = [](void** ptr, size_t bytes) -> bool {
        if (bytes == 0) { *ptr = nullptr; return true; }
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
    ok &= alloc_zero((void**)&s->d_mirror_idx, (size_t)weight_count * sizeof(uint32_t));
    ok &= alloc_zero((void**)&s->d_is_mir_flag, (size_t)weight_count * sizeof(uint8_t));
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
    ok &= alloc_zero((void**)&s->d_head_grad, (size_t)MAX_GROUPS * s->L.head_len * sizeof(float));
    ok &= alloc_zero((void**)&s->d_group_stats, (size_t)MAX_GROUPS * 4 * sizeof(float));
    for (int slot = 0; slot < 2; ++slot) {
        ok &= alloc_zero((void**)&s->d_records[slot], (size_t)MAX_GROUPS * block_cap * sizeof(RawRecord));
        ok &= alloc_zero((void**)&s->d_groups[slot], MAX_GROUPS * sizeof(GroupMeta));
        ok &= alloc_zero((void**)&s->d_bucket_emb_lr[slot], MAX_BUCKETS * sizeof(float));
        ok &= (hipEventCreateWithFlags(&s->slot_done[slot], hipEventDisableTiming) == hipSuccess);
        ok &= (hipEventRecord(s->slot_done[slot], s->stream) == hipSuccess);
    }
    ok &= alloc_zero((void**)&s->d_metrics, 3 * sizeof(double));
    if (!ok) { fprintf(stderr, "plan_ab2_create failed\n"); return nullptr; }

    (void)hipMemcpy(s->d_mirror_idx, h_mirror_idx, (size_t)weight_count * sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_is_mir_flag, h_is_mir_flag, (size_t)weight_count * sizeof(uint8_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_emb, h_init_emb, emb_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_heads, h_init_heads, head_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_bias_w, h_init_bias, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice);
    (void)hipDeviceSynchronize();
    return s;
}

int plan_ab2_reset_epoch_stats(PlanAB2State* s) {
    HIP_CHECK(hipMemsetAsync(s->d_metrics, 0, 3 * sizeof(double), s->stream));
    return 0;
}

#define LAUNCH2_FB(ID) \
    hipLaunchKernelGGL((plan_ab2_fwd_bwd_kernel<ID>), \
        dim3(num_groups * wgs_per_group), dim3(B_WG * 32), 0, s->stream, \
        num_groups, (int)start, wgs_per_group, s->weight_count, s->huber_delta, \
        s->d_groups[slot], s->d_records[slot], s->d_mirror_idx, s->d_is_mir_flag, \
        s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w, \
        s->d_head_grad, s->d_group_stats, \
        s->d_emb_grad, s->d_emb_hits, s->d_emb_seen, s->d_emb_touched, s->d_emb_touched_cnt, \
        s->d_mob_grad, s->d_mob_g2, s->d_mob_hits, \
        s->d_bias_grad, s->d_bias_g2, s->d_bias_hits)

int plan_ab2_train_superblock(
    PlanAB2State* s, int num_groups, const GroupMeta* h_groups,
    const RawRecord* h_records, uint32_t total_records, const float* h_bucket_emb_lr
) {
    if (num_groups <= 0 || num_groups > MAX_GROUPS) return -1;
    uint32_t max_count = 0;
    for (int g = 0; g < num_groups; ++g) if (h_groups[g].count > max_count) max_count = h_groups[g].count;
    int slot = s->cur_slot;
    s->cur_slot ^= 1;
    HIP_CHECK(hipEventSynchronize(s->slot_done[slot]));
    HIP_CHECK(hipMemcpyAsync(s->d_groups[slot], h_groups, (size_t)num_groups * sizeof(GroupMeta), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_records[slot], h_records, (size_t)total_records * sizeof(RawRecord), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_bucket_emb_lr[slot], h_bucket_emb_lr, MAX_BUCKETS * sizeof(float), hipMemcpyHostToDevice, s->stream));

    int chunk = (int)s->batch_size;
    int wgs_per_group = (chunk + B_WG - 1) / B_WG;
    for (uint32_t start = 0; start < max_count; start += (uint32_t)chunk) {
        switch (s->arch_id) {
            case 0: LAUNCH2_FB(0); break;
            case 1: LAUNCH2_FB(1); break;
            case 2: LAUNCH2_FB(2); break;
            case 3: LAUNCH2_FB(3); break;
            case 4: LAUNCH2_FB(4); break;
            case 5: LAUNCH2_FB(5); break;
            case 6: LAUNCH2_FB(6); break;
            case 7: LAUNCH2_FB(7); break;
            case 8: LAUNCH2_FB(8); break;
            case 9: LAUNCH2_FB(9); break;
            case 10: LAUNCH2_FB(10); break;
            default: return -2;
        }
        hipLaunchKernelGGL(
            plan_ab2_update_emb_adamw_kernel,
            dim3(1024), dim3(64), 0, s->stream,
            s->weight_count, s->emb_decay, s->L.emb_clip, s->d_bucket_emb_lr[slot],
            s->d_emb_touched, s->d_emb_touched_cnt,
            s->d_emb, s->d_emb_m, s->d_emb_v, s->d_emb_step, s->d_emb_grad, s->d_emb_hits
        );
        hipLaunchKernelGGL(
            plan_ab2_update_heads_kernel,
            dim3(num_groups), dim3(256), 0, s->stream,
            s->arch_id, num_groups, (int)start, chunk, s->dense_decay, s->lin_l2,
            s->d_groups[slot], s->d_heads, s->d_head_m, s->d_head_v, s->d_head_step, s->d_head_grad,
            s->d_group_stats, s->d_metrics,
            s->d_mob_w, s->d_mob_sq, s->d_mob_seen, s->d_mob_grad, s->d_mob_g2, s->d_mob_hits,
            s->d_bias_w, s->d_bias_sq, s->d_bias_seen, s->d_bias_grad, s->d_bias_g2, s->d_bias_hits,
            s->d_emb_touched_cnt
        );
    }
    HIP_CHECK(hipEventRecord(s->slot_done[slot], s->stream));
    return 0;
}

int plan_ab2_get_metrics(PlanAB2State* s, double* h_metrics) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_metrics, s->d_metrics, 3 * sizeof(double), hipMemcpyDeviceToHost));
    return 0;
}

#define LAUNCH2_EV(ID) \
    hipLaunchKernelGGL((plan_ab2_eval_kernel<ID>), \
        dim3((n + B_WG - 1) / B_WG), dim3(B_WG * 32), 0, s->stream, \
        n, phase, s->weight_count, quant_q8, \
        d_rec, s->d_mirror_idx, s->d_is_mir_flag, \
        s->d_emb, s->d_heads, s->d_mob_w, s->d_bias_w, d_out)

int plan_ab2_eval_batch(
    PlanAB2State* s, uint32_t phase, int n, int quant_q8,
    const RawRecord* h_records, float* h_out_preds
) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    RawRecord* d_rec = nullptr; float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_rec, (size_t)n * sizeof(RawRecord)));
    HIP_CHECK(hipMalloc(&d_out, (size_t)n * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_rec, h_records, (size_t)n * sizeof(RawRecord), hipMemcpyHostToDevice));
    switch (s->arch_id) {
        case 0: LAUNCH2_EV(0); break;
        case 1: LAUNCH2_EV(1); break;
        case 2: LAUNCH2_EV(2); break;
        case 3: LAUNCH2_EV(3); break;
        case 4: LAUNCH2_EV(4); break;
        case 5: LAUNCH2_EV(5); break;
        case 6: LAUNCH2_EV(6); break;
        case 7: LAUNCH2_EV(7); break;
        case 8: LAUNCH2_EV(8); break;
        case 9: LAUNCH2_EV(9); break;
        case 10: LAUNCH2_EV(10); break;
        default: return -2;
    }
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_out_preds, d_out, (size_t)n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_rec)); HIP_CHECK(hipFree(d_out));
    return 0;
}

int plan_ab2_apply_bias_deltas(PlanAB2State* s, const float* h_deltas) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    float* d_del = nullptr;
    HIP_CHECK(hipMalloc(&d_del, PHASE_COUNT * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_del, h_deltas, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(plan_ab2_apply_bias_deltas_kernel, dim3(1), dim3(64), 0, s->stream, s->d_bias_w, d_del);
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipFree(d_del));
    return 0;
}

int plan_ab2_download_weights(
    PlanAB2State* s,
    float* h_emb,
    uint32_t* h_emb_seen,
    float* h_heads,
    float* h_mob_w,
    uint32_t* h_mob_seen,
    float* h_bias_w
) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    size_t emb_states = (size_t)s->L.n_buckets * s->weight_count;
    HIP_CHECK(hipMemcpy(h_emb, s->d_emb, emb_states * 64 * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_emb_seen, s->d_emb_seen, emb_states * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_heads, s->d_heads, (size_t)PHASE_COUNT * s->L.head_len * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_w, s->d_mob_w, (size_t)PHASE_COUNT * MOB_COUNT * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_mob_seen, s->d_mob_seen, (size_t)PHASE_COUNT * MOB_COUNT * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_bias_w, s->d_bias_w, PHASE_COUNT * sizeof(float), hipMemcpyDeviceToHost));
    return 0;
}

void plan_ab2_destroy(PlanAB2State* s) {
    if (!s) return;
    (void)hipStreamDestroy(s->stream);
    for (int slot = 0; slot < 2; ++slot) {
        (void)hipEventDestroy(s->slot_done[slot]);
        (void)hipFree(s->d_records[slot]);
        (void)hipFree(s->d_groups[slot]);
        (void)hipFree(s->d_bucket_emb_lr[slot]);
    }
    (void)hipFree(s->d_emb); (void)hipFree(s->d_emb_m); (void)hipFree(s->d_emb_v);
    (void)hipFree(s->d_emb_step); (void)hipFree(s->d_emb_seen);
    (void)hipFree(s->d_emb_grad); (void)hipFree(s->d_emb_hits);
    (void)hipFree(s->d_emb_touched); (void)hipFree(s->d_emb_touched_cnt);
    (void)hipFree(s->d_mirror_idx); (void)hipFree(s->d_is_mir_flag);
    (void)hipFree(s->d_mob_w); (void)hipFree(s->d_mob_sq); (void)hipFree(s->d_mob_seen);
    (void)hipFree(s->d_mob_grad); (void)hipFree(s->d_mob_g2); (void)hipFree(s->d_mob_hits);
    (void)hipFree(s->d_bias_w); (void)hipFree(s->d_bias_sq); (void)hipFree(s->d_bias_seen);
    (void)hipFree(s->d_bias_grad); (void)hipFree(s->d_bias_g2); (void)hipFree(s->d_bias_hits);
    (void)hipFree(s->d_heads); (void)hipFree(s->d_head_m); (void)hipFree(s->d_head_v);
    (void)hipFree(s->d_head_step); (void)hipFree(s->d_head_grad); (void)hipFree(s->d_group_stats);
    (void)hipFree(s->d_metrics);
    delete s;
}

} // extern "C"
