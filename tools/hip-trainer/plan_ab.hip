// Unified AMD ROCm/HIP GPU screening kernels for Plan A (A0..A4) and Plan B (B1..B2).
// All 7 Stage-1 architectures run in FP32 training with Sparse AdamW + AdaGrad (when linear),
// and evaluate in both FP32 and exact quantized i8 + Pairwise Q8 (0..255) on GPU!
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return (int)_e; \
    } \
} while (0)

static constexpr int DIRS = 4;
static constexpr int BUCKETS = 6;
static constexpr int PHASE_COUNT = 60;
static constexpr int MOB_COUNT = 128;
static constexpr int MAX_PAT = 14;
static constexpr int MAX_FEAT = 56;
static constexpr int MAX_PAT_SQ = 10;
static constexpr int MAX_EMB = 56;     // max channels per state (48 emb + 8 skip = 56)
static constexpr int MAX_GLOB = 11;
static constexpr int SECOND = 16;
static constexpr int SKIP_DIM = 8;
static constexpr int MAX_GROUPS = 16;
static constexpr uint32_t MAX_TOUCHED = 524288;
static constexpr int B_WG = 4;         // 4 boards/workgroup = 128 threads (4 Wave32s, <=54 KiB LDS)

// Arch IDs:
// 0: A0 (M3 baseline: 14pat, 32d, 3 glob, 60ph linear)
// 1: A1 (M3-2Slot: 14pat, 32d, 3 glob, 60ph linear, S=A+B C4 + D=A-B local 16->16)
// 2: A2 (M3+11Glob: 14pat, 32d, 11 glob, 60ph linear)
// 3: A3 (M3-Spatial40: 14pat, 32d main + 8d 4-group local, 11 glob, 60ph linear, S+D+4grp)
// 4: A4 (Pure NNUE 14pat: 48d emb + 8d skip, 11 glob, no 60ph linear, 2Slot S+D)
// 5: B1 (Pure NNUE Line46 D4 Basic: 12pat, 48d emb + 8d skip, 11 glob, exact D4 Card+Diag)
// 6: B2 (Pure NNUE Line46 D4 4-Grp: 12pat, 48d emb + 8d skip, 11 glob, exact D4 S_card+S_diag+D_card+D_diag)

// Constant pattern & edge stability tables
__constant__ int c_n_patterns;
__constant__ int c_n_features;
__constant__ uint8_t c_pat_nsq[MAX_PAT];
__constant__ uint8_t c_pat_coords[MAX_PAT][DIRS][MAX_PAT_SQ];
__constant__ uint32_t c_pat_offsets[MAX_PAT];
__constant__ uint8_t c_pat_slot[MAX_PAT];   // 0=A/card_row, 1=B/card_edge, 2=diag_line, 3=diag_corner
__constant__ uint8_t c_pat_grp4[MAX_PAT];   // 0..3 for A3 4-group local
__constant__ uint8_t c_edge_stab[65536];    // 64 KiB edge stability LUT (fits in constant cache / L1!)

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

// Head layout helper (computed identically on CPU and GPU)
struct HeadLayout {
    int n_glob;
    int emb_dim;      // stored channels per state (32, 40, or 56=48+8skip)
    int main_dim;     // main nonlinear channels (32 or 48)
    int local_dim;    // extra per-state local channels (0 or 8 for A3)
    int skip_dim;     // 0 or 8 (for A4, B1, B2)
    int use_lin;      // 1 (A0..A3) or 0 (A4, B1, B2)
    int d4_exact;     // 1 for B1, B2
    int main_pw;      // main_dim / 2 (16 or 24)
    int n_c4_blocks;  // 1 (A0..A4: 4*main_pw) or 2 (B1,B2: Card 4*24 + Diag 4*24 = 192)
    int local_in;     // local same-dir inputs into W2: 0(A0,A2,B1), 16(A1), 32(A3:16+16), 24(A4), 48(B2:24 card + 24 diag)

    // Offsets inside flat head[HEAD_LEN]:
    int off_w1_glob;  // n_glob * main_dim (and for B1/B2, Card & Diag share or have 2*main_dim; let's use 2*main_dim for B1/B2!)
    int n_b1_total;   // main_dim (A0..A4), or main_dim + 32 (A3: 32 main + 4*8 local), or 2*main_dim (B1/B2: Card 48 + Diag 48)
    int off_b1;
    int off_w2_c4;    // n_c4_blocks * 4 * main_pw * SECOND
    int off_w2_loc;   // local_in * SECOND
    int off_b2;       // SECOND
    int off_out;      // SECOND
    int off_skip_w;   // SKIP_DIM (if skip_dim > 0)
    int off_bias;     // 1
    int head_len;
};

__host__ __device__ constexpr HeadLayout make_layout(int arch_id) {
    HeadLayout L{};
    L.n_glob = (arch_id <= 1) ? 3 : 11;
    L.use_lin = (arch_id <= 3) ? 1 : 0;
    L.d4_exact = (arch_id >= 5) ? 1 : 0;
    L.skip_dim = (arch_id >= 4) ? SKIP_DIM : 0;
    L.local_dim = (arch_id == 3) ? 8 : 0;
    L.main_dim = (arch_id >= 4) ? 48 : 32;
    L.emb_dim = L.main_dim + L.local_dim + L.skip_dim; // 32, 32, 32, 40, 56, 56, 56
    L.main_pw = L.main_dim / 2; // 16 or 24
    L.n_c4_blocks = (arch_id >= 5) ? 2 : 1; // B1/B2 have Card (4*24) + Diag (4*24)
    if (arch_id == 0 || arch_id == 2 || arch_id == 5) L.local_in = 0;
    else if (arch_id == 1) L.local_in = 16;          // D=A-B PW16
    else if (arch_id == 3) L.local_in = 16 + 16;     // D=A-B PW16 + 4grp*PW4
    else if (arch_id == 4) L.local_in = 24;          // D=A-B PW24
    else L.local_in = 24 + 24;                       // B2: D_card PW24 + D_diag PW24

    // b1 / w1_glob slots:
    // A0,A1,A2: 32 (main)
    // A3: 32 (main) + 32 (4 groups * 8) = 64
    // A4: 48 (main)
    // B1,B2: 48 (card) + 48 (diag) = 96
    if (arch_id == 3) L.n_b1_total = 64;
    else if (arch_id >= 5) L.n_b1_total = 96;
    else L.n_b1_total = L.main_dim;

    L.off_w1_glob = 0;
    L.off_b1 = L.n_glob * L.n_b1_total;
    L.off_w2_c4 = L.off_b1 + L.n_b1_total;
    L.off_w2_loc = L.off_w2_c4 + L.n_c4_blocks * 4 * L.main_pw * SECOND;
    L.off_b2 = L.off_w2_loc + L.local_in * SECOND;
    L.off_out = L.off_b2 + SECOND;
    L.off_skip_w = L.off_out + SECOND;
    L.off_bias = L.off_skip_w + L.skip_dim;
    L.head_len = L.off_bias + 1;
    return L;
}

struct PlanABState {
    int arch_id;
    HeadLayout L;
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

    // Mirror index map for D4 (B1/B2) or linear (A0..A3)
    uint32_t* d_mirror_idx;      // [weight_count] canonical mirror state
    uint8_t*  d_is_mir_flag;     // [weight_count] 1 if raw > mirror(raw), 2 if self-sym, 0 else

    // Linear 60ph (only allocated when L.use_lin == 1)
    float* d_lin_w;
    float* d_lin_sq;
    uint32_t* d_lin_seen;
    float* d_lin_grad;
    float* d_lin_g2;
    uint32_t* d_lin_hits;
    uint32_t* d_lin_touched;
    uint32_t* d_lin_touched_cnt;

    // Mobility & phase bias (always allocated — tiny 15 KiB!)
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

__device__ __forceinline__ uint64_t adj8_gpu(uint64_t b) {
    const uint64_t not_a = 0xfefefefefefefefeULL;
    const uint64_t not_h = 0x7f7f7f7f7f7f7f7fULL;
    uint64_t lr = ((b & not_h) << 1) | ((b & not_a) >> 1);
    uint64_t h = b | lr;
    return lr | (h << 8) | (h >> 8);
}

__device__ __forceinline__ uint32_t extract_col_byte(uint64_t b, int col) {
    uint32_t out = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        out |= (uint32_t)(((b >> (r * 8 + col)) & 1ULL) << r);
    }
    return out;
}

__device__ __forceinline__ uint32_t stable_edge_count_gpu(uint64_t p, uint64_t o) {
    // 4 edges (top, bottom, left, right); subtract double-counted corners!
    uint32_t top_p = (uint32_t)(p & 0xFFu);
    uint32_t top_o = (uint32_t)(o & 0xFFu);
    uint32_t bot_p = (uint32_t)((p >> 56) & 0xFFu);
    uint32_t bot_o = (uint32_t)((o >> 56) & 0xFFu);
    uint32_t lft_p = extract_col_byte(p, 0);
    uint32_t lft_o = extract_col_byte(o, 0);
    uint32_t rgt_p = extract_col_byte(p, 7);
    uint32_t rgt_o = extract_col_byte(o, 7);

    uint32_t st_top = c_edge_stab[((top_p | top_o) << 8) | top_p];
    uint32_t st_bot = c_edge_stab[((bot_p | bot_o) << 8) | bot_p];
    uint32_t st_lft = c_edge_stab[((lft_p | lft_o) << 8) | lft_p];
    uint32_t st_rgt = c_edge_stab[((rgt_p | rgt_o) << 8) | rgt_p];
    // Clear corner bits from vertical edges to avoid double counting
    st_lft &= 0x7Eu;
    st_rgt &= 0x7Eu;
    return __popc(st_top) + __popc(st_bot) + __popc(st_lft) + __popc(st_rgt);
}

__device__ __forceinline__ void compute_globals_gpu(uint64_t p, uint64_t o, int n_glob, uint32_t& mob_idx, float* out_g) {
    uint32_t own_m = __popcll(get_moves_gpu(p, o));
    uint32_t opp_m = __popcll(get_moves_gpu(o, p));
    uint32_t own_d = __popcll(p);
    mob_idx = 64u + own_m - opp_m;
    uint32_t g0 = own_m * 4u; if (g0 > 127u) g0 = 127u;
    uint32_t g1 = opp_m * 4u; if (g1 > 127u) g1 = 127u;
    uint32_t g2 = own_d * 2u; if (g2 > 127u) g2 = 127u;
    out_g[0] = (float)g0 * (1.0f / 127.0f);
    out_g[1] = (float)g1 * (1.0f / 127.0f);
    out_g[2] = (float)g2 * (1.0f / 127.0f);
    if (n_glob > 3) {
        uint64_t empty = ~(p | o);
        uint64_t adj_e = adj8_gpu(empty);
        uint32_t my_f = __popcll(p & adj_e);
        uint32_t op_f = __popcll(o & adj_e);
        uint32_t my_pm = __popcll(empty & adj8_gpu(o));
        uint32_t op_pm = __popcll(empty & adj8_gpu(p));
        const uint64_t CORNERS = 0x8100000000000081ULL;
        uint32_t my_c = __popcll(p & CORNERS);
        uint32_t op_c = __popcll(o & CORNERS);
        uint32_t my_se = stable_edge_count_gpu(p, o);
        uint32_t op_se = stable_edge_count_gpu(o, p);
        uint32_t g3 = my_f * 4u; if (g3 > 127u) g3 = 127u;
        uint32_t g4 = op_f * 4u; if (g4 > 127u) g4 = 127u;
        uint32_t g5 = my_pm * 4u; if (g5 > 127u) g5 = 127u;
        uint32_t g6 = op_pm * 4u; if (g6 > 127u) g6 = 127u;
        out_g[3] = (float)g3 * (1.0f / 127.0f);
        out_g[4] = (float)g4 * (1.0f / 127.0f);
        out_g[5] = (float)g5 * (1.0f / 127.0f);
        out_g[6] = (float)g6 * (1.0f / 127.0f);
        out_g[7] = (float)my_c * 0.25f;
        out_g[8] = (float)op_c * 0.25f;
        out_g[9] = (float)my_se * (1.0f / 28.0f);
        out_g[10] = (float)op_se * (1.0f / 28.0f);
    }
}

__device__ __forceinline__ uint32_t extract_feat_gpu(uint64_t p, uint64_t o, int pat, int rot) {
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

// Helper: D4-exact read of channel k from state `raw_idx`
__device__ __forceinline__ float load_emb_ch(
    const float* __restrict__ emb,
    uint32_t bucket_off,
    int emb_dim,
    uint32_t raw_idx,
    int k,
    bool d4_exact,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag
) {
    if (!d4_exact) {
        return emb[(size_t)(bucket_off + raw_idx) * emb_dim + k];
    }
    uint32_t c = mirror_idx[raw_idx];
    uint8_t fl = is_mir_flag[raw_idx];
    if (fl == 1u) {
        return emb[(size_t)(bucket_off + c) * emb_dim + (k ^ 1)];
    } else if (fl == 2u) {
        // Self-symmetric state: average pair (k, k^1) to enforce exact mirror invariance!
        float v0 = emb[(size_t)(bucket_off + c) * emb_dim + k];
        float v1 = emb[(size_t)(bucket_off + c) * emb_dim + (k ^ 1)];
        return 0.5f * (v0 + v1);
    }
    return emb[(size_t)(bucket_off + c) * emb_dim + k];
}

// Helper: Quantized i8 read of channel k (for exact Q8 evaluation!)
__device__ __forceinline__ float load_emb_ch_i8(
    const float* __restrict__ emb,
    uint32_t bucket_off,
    int emb_dim,
    uint32_t raw_idx,
    int k,
    bool d4_exact,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag
) {
    float v = load_emb_ch(emb, bucket_off, emb_dim, raw_idx, k, d4_exact, mirror_idx, is_mir_flag);
    float q = rintf(fminf(fmaxf(v, -1.0f), 1.0f) * 128.0f);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return q * (1.0f / 128.0f);
}

// Forward+Backward kernel: 1 board per Wave32 (32 threads), 4 boards per WG (128 threads).
// General across all 7 Stage-1 architectures (A0..A4, B1..B2) with compile-time ARCH_ID specialization!
template<int ARCH_ID>
__global__ void __launch_bounds__(128, 1) plan_ab_fwd_bwd_kernel(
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
    constexpr HeadLayout L = make_layout(ARCH_ID);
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
    const uint32_t bucket = (phase / 10u < (uint32_t)BUCKETS) ? (phase / 10u) : (uint32_t)(BUCKETS - 1);
    const uint32_t bucket_off = bucket * weight_count;
    const uint32_t phase_lin_off = phase * weight_count;

    // Max head_len across all 7 archs: B2 has 11*96 + 96 + 2*4*24*16 + 48*16 + 16 + 16 + 8 + 1 = 5033 floats (~20 KiB)
    // Shared memory per WG: head (20KB) + hgrad (20KB) + per-board scratch (~12KB) <= 54KB < 64KB LDS!
    __shared__ float s_head[L.head_len];
    __shared__ float s_hgrad[L.head_len];
    __shared__ uint32_t s_pat[B_WG][MAX_FEAT];
    __shared__ float s_glob[B_WG][MAX_GLOB];
    __shared__ uint32_t s_mob[B_WG];
    // Max src per board: C4 blocks (up to 192) + local_in*4 (up to 192)
    constexpr int C4_TOTAL = L.n_c4_blocks * 4 * L.main_pw;
    constexpr int LOC_TOTAL = (L.local_in > 0 ? L.local_in * 4 : 1);
    __shared__ float s_c4[B_WG][C4_TOTAL];
    __shared__ float s_loc[B_WG][LOC_TOTAL];
    __shared__ float s_d2[B_WG][DIRS * SECOND];
    __shared__ float s_c4_g[B_WG][C4_TOTAL];
    __shared__ float s_loc_g[B_WG][LOC_TOTAL];
    __shared__ float s_skip_acc[B_WG][SKIP_DIM];
    __shared__ float s_wg_stats[4];

    const float* __restrict__ g_head = heads + (size_t)phase * L.head_len;
    for (int i = tid; i < L.head_len; i += B_WG * 32) {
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

        // 1. Extract features + globals
        const int n_pat = c_n_patterns;
        const int n_feat = c_n_features;
        for (int f = lane; f < n_feat; f += 32) {
            s_pat[wid][f] = extract_feat_gpu(p_bits, o_bits, f >> 2, f & 3);
        }
        if (lane == 0) {
            compute_globals_gpu(p_bits, o_bits, L.n_glob, s_mob[wid], s_glob[wid]);
        }
        __builtin_amdgcn_wave_barrier();

        // 2. Linear or 8d Skip prediction
        float add_pred = 0.0f;
        if constexpr (L.use_lin == 1) {
            float lin_part = 0.0f;
            for (int f = lane; f < n_feat; f += 32) {
                uint32_t ci = mirror_idx[s_pat[wid][f]];
                lin_part += lin_w[phase_lin_off + ci];
            }
            if (lane == 0) {
                lin_part += mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];
            }
            add_pred = wave32_sum(lin_part);
        } else {
            // Pure NNUE: 8d additive skip (mirror-shared!) + mob_w + bias_w
            if (lane < SKIP_DIM) {
                float sa = 0.0f;
                const int skip_off = L.main_dim + L.local_dim;
                for (int pat = 0; pat < n_pat; ++pat) {
                    // For B1/B2 diag8 (pat==11), only r=0,1 are unique diagonals!
                    int r_end = (L.d4_exact && pat == 11) ? 2 : 4;
                    for (int r = 0; r < r_end; ++r) {
                        uint32_t raw = s_pat[wid][pat * 4 + r];
                        uint32_t st = L.d4_exact ? mirror_idx[raw] : raw;
                        sa += emb[(size_t)(bucket_off + st) * L.emb_dim + skip_off + lane];
                    }
                }
                s_skip_acc[wid][lane] = sa;
            }
            __builtin_amdgcn_wave_barrier();
            float sp = 0.0f;
            if (lane < SKIP_DIM) {
                sp = s_skip_acc[wid][lane] * s_head[L.off_skip_w + lane];
            } else if (lane == 8) {
                sp = mob_w[phase * MOB_COUNT + s_mob[wid]] + bias_w[phase];
            }
            add_pred = wave32_sum(sp);
        }

        // Helper lambda for global base[b1_idx]
        auto calc_base = [&](int b1_idx) -> float {
            float b = s_head[L.off_b1 + b1_idx];
            #pragma unroll
            for (int g = 0; g < L.n_glob; ++g) {
                b += s_glob[wid][g] * s_head[L.off_w1_glob + g * L.n_b1_total + b1_idx];
            }
            return b;
        };

        // 3. NN Layer 1 accumulation & Pairwise (arch-specific clean paths)
        // Store pre-activations in registers per thread!
        // For main_dim == 32: 1 pass (lane 0..31); for main_dim == 48: 2 passes (ch0 = lane if <32, ch1 = lane+32 if <16)
        constexpr int N_PASS = (L.main_dim <= 32) ? 1 : 2;
        float preA[N_PASS][4];
        float preB[N_PASS][4];
        float pre_loc[4]; // for A3 8d*4groups (lane 0..31 -> grp = lane/8, ch = lane%8)

        #pragma unroll
        for (int p = 0; p < N_PASS; ++p) {
            int ch = lane + p * 32;
            if (ch < L.main_dim) {
                if constexpr (ARCH_ID == 0 || ARCH_ID == 2) {
                    float bk = calc_base(ch);
                    float s0 = bk, s1 = bk, s2 = bk, s3 = bk;
                    for (int pat = 0; pat < n_pat; ++pat) {
                        s0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * L.emb_dim + ch];
                        s1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * L.emb_dim + ch];
                        s2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * L.emb_dim + ch];
                        s3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * L.emb_dim + ch];
                    }
                    preA[p][0] = s0; preA[p][1] = s1; preA[p][2] = s2; preA[p][3] = s3;
                } else if constexpr (ARCH_ID == 1 || ARCH_ID == 3 || ARCH_ID == 4) {
                    // 2Slot: A = Edge/Corner (slot==0), B = Row/Diag (slot==1)
                    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (int pat = 0; pat < n_pat; ++pat) {
                        float v0 = emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * L.emb_dim + ch];
                        float v1 = emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * L.emb_dim + ch];
                        float v2 = emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * L.emb_dim + ch];
                        float v3 = emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * L.emb_dim + ch];
                        if (c_pat_slot[pat] == 0) {
                            a0 += v0; a1 += v1; a2 += v2; a3 += v3;
                        } else {
                            b0 += v0; b1 += v1; b2 += v2; b3 += v3;
                        }
                    }
                    float bk = calc_base(ch);
                    // preA = S = A + B + base; preB = D = A - B + base
                    preA[p][0] = a0 + b0 + bk; preA[p][1] = a1 + b1 + bk;
                    preA[p][2] = a2 + b2 + bk; preA[p][3] = a3 + b3 + bk;
                    preB[p][0] = a0 - b0 + bk; preB[p][1] = a1 - b1 + bk;
                    preB[p][2] = a2 - b2 + bk; preB[p][3] = a3 - b3 + bk;
                } else {
                    // B1 (ARCH 5) & B2 (ARCH 6): Line46 Exact D4!
                    // Slot 0 = Card Rows/Cols (0..3), Slot 1 = Card Edge (4), Slot 2 = Diag Lines (6..11), Slot 3 = Diag Corner (5)
                    float c0a=0,c1a=0,c2a=0,c3a=0, c0b=0,c1b=0,c2b=0,c3b=0;
                    float d0a=0,d1a=0,d2a=0,d3a=0, d0b=0,d1b=0,d2b=0,d3b=0;
                    for (int pat = 0; pat < n_pat; ++pat) {
                        float v0 = load_emb_ch(emb, bucket_off, L.emb_dim, s_pat[wid][pat * 4 + 0], ch, true, mirror_idx, is_mir_flag);
                        float v1 = load_emb_ch(emb, bucket_off, L.emb_dim, s_pat[wid][pat * 4 + 1], ch, true, mirror_idx, is_mir_flag);
                        float v2 = load_emb_ch(emb, bucket_off, L.emb_dim, s_pat[wid][pat * 4 + 2], ch, true, mirror_idx, is_mir_flag);
                        float v3 = load_emb_ch(emb, bucket_off, L.emb_dim, s_pat[wid][pat * 4 + 3], ch, true, mirror_idx, is_mir_flag);
                        uint8_t sl = c_pat_slot[pat];
                        if (sl == 0) { c0a += v0; c1a += v1; c2a += v2; c3a += v3; }
                        else if (sl == 1) { c0b += v0; c1b += v1; c2b += v2; c3b += v3; }
                        else if (sl == 2) { d0a += v0; d1a += v1; d2a += v2; d3a += v3; }
                        else { d0b += v0; d1b += v1; d2b += v2; d3b += v3; }
                    }
                    float bk_c = calc_base(ch);
                    float bk_d = calc_base(L.main_dim + ch);
                    // preA = Card S = c_row + c_edge + bk_c; preB = Diag S = d_line + d_corner + bk_d
                    preA[p][0] = c0a + c0b + bk_c; preA[p][1] = c1a + c1b + bk_c;
                    preA[p][2] = c2a + c2b + bk_c; preA[p][3] = c3a + c3b + bk_c;
                    preB[p][0] = d0a + d0b + bk_d; preB[p][1] = d1a + d1b + bk_d;
                    preB[p][2] = d2a + d2b + bk_d; preB[p][3] = d3a + d3b + bk_d;
                    // For B2 (ARCH 6), compute D_card = c_edge - c_row + bk_c and D_diag = d_corner - d_line + bk_d
                    // We store D_card / D_diag PW directly into s_loc!
                    if constexpr (ARCH_ID == 6) {
                        // Compute D_card and D_diag Pairwise right here via shared temp? Even cleaner: write pre to temp LDS or compute via shuffle!
                        // Wait: for ch=0..47, pairwise pairs (ch, ch+24). Since N_PASS=2, store D_card/D_diag in s_loc_g temporarily!
                        // No, let's compute via shared buffer s_d_tmp below!
                        // Actually s_c4_g[wid] has 192 floats (4*48) and isn't used until backward! Reuse s_c4_g & s_loc_g as temp!
                        s_c4_g[wid][0 * 48 + ch] = c0b - c0a + bk_c;
                        s_c4_g[wid][1 * 48 + ch] = c1b - c1a + bk_c;
                        s_c4_g[wid][2 * 48 + ch] = c2b - c2a + bk_c;
                        s_c4_g[wid][3 * 48 + ch] = c3b - c3a + bk_c;
                        s_loc_g[wid][0 * 48 + ch] = d0b - d0a + bk_d;
                        s_loc_g[wid][1 * 48 + ch] = d1b - d1a + bk_d;
                        s_loc_g[wid][2 * 48 + ch] = d2b - d2a + bk_d;
                        s_loc_g[wid][3 * 48 + ch] = d3b - d3a + bk_d;
                    }
                }
            }
        }
        // A3 extra 8d * 4 groups
        if constexpr (ARCH_ID == 3) {
            int g4 = lane >> 3;  // 0..3
            int lch = lane & 7;  // 0..7
            float bk = calc_base(32 + lane);
            float l0 = bk, l1 = bk, l2 = bk, l3 = bk;
            for (int pat = 0; pat < n_pat; ++pat) {
                if (c_pat_grp4[pat] == g4) {
                    l0 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 0]) * L.emb_dim + 32 + lch];
                    l1 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 1]) * L.emb_dim + 32 + lch];
                    l2 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 2]) * L.emb_dim + 32 + lch];
                    l3 += emb[(size_t)(bucket_off + s_pat[wid][pat * 4 + 3]) * L.emb_dim + 32 + lch];
                }
            }
            pre_loc[0] = l0; pre_loc[1] = l1; pre_loc[2] = l2; pre_loc[3] = l3;
        }
        __builtin_amdgcn_wave_barrier();

        // Compute Pairwise activations into s_c4 and s_loc!
        // Note: For main_dim==32 (main_pw==16), lane<16 pairs (lane, lane+16) via __shfl_xor(16)!
        // For main_dim==48 (main_pw==24), we pair (ch, ch+24) for ch=0..23!
        // Use a tiny LDS scratch s_pre_a[B_WG][4*48] or reuse! Let's compute 48d pairwise cleanly using registers/LDS.
        if constexpr (L.main_dim == 32) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(preA[0][r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 16, 32);
                if (lane < 16) s_c4[wid][r * 16 + lane] = h * hp;
            }
            if constexpr (ARCH_ID == 1 || ARCH_ID == 3) {
                for (int r = 0; r < 4; ++r) {
                    float h = fminf(fmaxf(preB[0][r], 0.0f), 1.0f);
                    float hp = __shfl_xor(h, 16, 32);
                    if (lane < 16) s_loc[wid][r * L.local_in + lane] = h * hp;
                }
            }
            if constexpr (ARCH_ID == 3) {
                // 4 groups of 8 -> Pairwise 4 each -> 16 floats at offset +16 inside s_loc!
                for (int r = 0; r < 4; ++r) {
                    float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                    float hp = __shfl_xor(h, 4, 32); // pairs (0..3 with 4..7) within each group of 8!
                    if ((lane & 7) < 4) {
                        int g4 = lane >> 3;
                        s_loc[wid][r * L.local_in + 16 + g4 * 4 + (lane & 3)] = h * hp;
                    }
                }
            }
        } else {
            // main_dim == 48 (A4, B1, B2): pair (2*j, 2*j+1) or (j, j+24)?
            // CRITICAL: For D4 exact (B1, B2), mirror swaps (ch <-> ch^1)!
            // If we pair (j, j+24) for j=0..23:
            //   mirror swaps (2k, 2k+1) in lo AND (2k+24, 2k+25) in hi -> so PW[2k] <-> PW[2k+1]!!
            // EXACT! Let's pair (j, j+24)!
            // Broadcast hi (ch 24..47) cleanly via wave shuffle:
            // lane 0..23 needs ch = lane (in pre[0] if lane<32) and ch = lane+24 (in pre[0] if lane<8, in pre[1] if lane>=8)!
            auto emit_pw48 = [&](float p_arr[N_PASS][4], float* dst, int dst_stride, int dst_off) {
                for (int r = 0; r < 4; ++r) {
                    float h0 = fminf(fmaxf(p_arr[0][r], 0.0f), 1.0f); // lane 0..31
                    float h1 = fminf(fmaxf(p_arr[1][r], 0.0f), 1.0f); // lane 0..15 -> ch 32..47
                    // Partner for lane j (0..23) is ch = j + 24:
                    // if j < 8 -> h0 from lane j + 24 (24..31); if j >= 8 -> h1 from lane j - 8 (0..15)
                    float hi_from_0 = __shfl(h0, (lane + 24) & 31, 32);
                    float hi_from_1 = __shfl(h1, (lane - 8) & 31, 32);
                    float hp = (lane < 8) ? hi_from_0 : hi_from_1;
                    if (lane < 24) dst[r * dst_stride + dst_off + lane] = h0 * hp;
                }
            };
            if constexpr (ARCH_ID == 4) {
                emit_pw48(preA, s_c4[wid], 24, 0);
                emit_pw48(preB, s_loc[wid], L.local_in, 0);
            } else {
                // B1 (ARCH 5) & B2 (ARCH 6): C4_TOTAL = 192 = Card[4*24] (0..95) + Diag[4*24] (96..191)
                emit_pw48(preA, s_c4[wid], 24, 0);
                emit_pw48(preB, s_c4[wid] + 96, 24, 0);
                if constexpr (ARCH_ID == 6) {
                    // Read D_card from s_c4_g and D_diag from s_loc_g (saved above!)
                    float pw_dd[4];
                    for (int r = 0; r < 4; ++r) {
                        if (lane < 24) {
                            float hc0 = fminf(fmaxf(s_c4_g[wid][r * 48 + lane], 0.0f), 1.0f);
                            float hc1 = fminf(fmaxf(s_c4_g[wid][r * 48 + lane + 24], 0.0f), 1.0f);
                            s_loc[wid][r * L.local_in + lane] = hc0 * hc1;
                            float hd0 = fminf(fmaxf(s_loc_g[wid][r * 48 + lane], 0.0f), 1.0f);
                            float hd1 = fminf(fmaxf(s_loc_g[wid][r * 48 + lane + 24], 0.0f), 1.0f);
                            pw_dd[r] = hd0 * hd1;
                        }
                    }
                    // Exact D4 equivariance: cardinal edge r combines its two adjacent corners (r and (r+3)&3)!
                    for (int r = 0; r < 4; ++r) {
                        if (lane < 24) {
                            s_loc[wid][r * L.local_in + 24 + lane] = 0.5f * (pw_dd[r] + pw_dd[(r + 3) & 3]);
                        }
                    }
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // 4. NN Layer 2 (C4 / D4 cyclic W2 + Local W2) + SCReLU + Output
        const int j = lane & 15;
        const int r_a = (lane >> 4) * 2;
        const int r_b = r_a + 1;
        const float b2_j = s_head[L.off_b2 + j];
        float p2_a = b2_j, p2_b = b2_j;

        // C4 blocks (1 block for A0..A4, 2 blocks Card+Diag for B1/B2)
        for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
            const int blk_src_off = blk * 4 * L.main_pw;
            const int blk_w2_off = L.off_w2_c4 + blk * 4 * L.main_pw * SECOND;
            for (int d = 0; d < 4; ++d) {
                const int src_a = blk_src_off + ((d + r_a) & 3) * L.main_pw;
                const int src_b = blk_src_off + ((d + r_b) & 3) * L.main_pw;
                const int w_base = blk_w2_off + d * L.main_pw * SECOND + j;
                #pragma unroll
                for (int s = 0; s < L.main_pw; ++s) {
                    float w = s_head[w_base + s * SECOND];
                    p2_a += s_c4[wid][src_a + s] * w;
                    p2_b += s_c4[wid][src_b + s] * w;
                }
            }
        }
        // Local same-direction W2
        if constexpr (L.local_in > 0) {
            for (int s = 0; s < L.local_in; ++s) {
                float w = s_head[L.off_w2_loc + s * SECOND + j];
                p2_a += s_loc[wid][r_a * L.local_in + s] * w;
                p2_b += s_loc[wid][r_b * L.local_in + s] * w;
            }
        }

        const float h2_a = screlu(p2_a);
        const float h2_b = screlu(p2_b);
        const float out_w_j = s_head[L.off_out + j];
        const float nn_out = wave32_sum((h2_a + h2_b) * out_w_j) + s_head[L.off_bias];

        // 5. Error & Huber grad
        const float pred = add_pred + nn_out;
        const float err = pred - target;
        const float grad = fminf(fmaxf(err, -huber_delta), huber_delta);

        if (lane == 0) {
            float abs_e = fabsf(err);
            float hloss = (abs_e <= huber_delta) ? (0.5f * abs_e * abs_e) : (huber_delta * (abs_e - 0.5f * huber_delta));
            atomicAdd(&s_wg_stats[0], abs_e);
            atomicAdd(&s_wg_stats[1], hloss);
            atomicAdd(&s_wg_stats[2], nn_out);
            atomicAdd(&s_wg_stats[3], 1.0f);
            atomicAdd(&s_hgrad[L.off_bias], grad);
        }

        // 6. Backward through Output & L2
        const float d2_a = screlu_grad(p2_a, grad * out_w_j);
        const float d2_b = screlu_grad(p2_b, grad * out_w_j);
        s_d2[wid][r_a * SECOND + j] = d2_a;
        s_d2[wid][r_b * SECOND + j] = d2_b;

        float g_out_s = grad * (h2_a + h2_b); g_out_s += __shfl_xor(g_out_s, 16, 32);
        float g_b2_s = d2_a + d2_b; g_b2_s += __shfl_xor(g_b2_s, 16, 32);
        if (lane < 16) {
            atomicAdd(&s_hgrad[L.off_out + j], g_out_s);
            atomicAdd(&s_hgrad[L.off_b2 + j], g_b2_s);
        }

        for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
            const int blk_src_off = blk * 4 * L.main_pw;
            const int blk_w2_off = L.off_w2_c4 + blk * 4 * L.main_pw * SECOND;
            for (int d = 0; d < 4; ++d) {
                const int src_a = blk_src_off + ((d + r_a) & 3) * L.main_pw;
                const int src_b = blk_src_off + ((d + r_b) & 3) * L.main_pw;
                const int w_base = blk_w2_off + d * L.main_pw * SECOND + j;
                #pragma unroll
                for (int s = 0; s < L.main_pw; ++s) {
                    float gw = d2_a * s_c4[wid][src_a + s] + d2_b * s_c4[wid][src_b + s];
                    gw += __shfl_xor(gw, 16, 32);
                    if (lane < 16) atomicAdd(&s_hgrad[w_base + s * SECOND], gw);
                }
            }
        }
        if constexpr (L.local_in > 0) {
            for (int s = 0; s < L.local_in; ++s) {
                float gw = d2_a * s_loc[wid][r_a * L.local_in + s] + d2_b * s_loc[wid][r_b * L.local_in + s];
                gw += __shfl_xor(gw, 16, 32);
                if (lane < 16) atomicAdd(&s_hgrad[L.off_w2_loc + s * SECOND + j], gw);
            }
        }
        // Skip weight gradient (Pure NNUE)
        if constexpr (L.skip_dim > 0) {
            if (lane < SKIP_DIM) {
                atomicAdd(&s_hgrad[L.off_skip_w + lane], grad * s_skip_acc[wid][lane]);
            }
        }
        __builtin_amdgcn_wave_barrier();

        // Save B2 D_card/D_diag pre-activations BEFORE overwriting s_c4_g / s_loc_g!
        float b2_dc[N_PASS][4], b2_dd[N_PASS][4];
        if constexpr (ARCH_ID == 6) {
            #pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                int ch = lane + p * 32;
                if (ch < 48) {
                    for (int r = 0; r < 4; ++r) {
                        b2_dc[p][r] = s_c4_g[wid][r * 48 + ch];
                        b2_dd[p][r] = s_loc_g[wid][r * 48 + ch];
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }

        // Compute s_c4_g & s_loc_g from s_head and s_d2
        for (int idx = lane; idx < C4_TOTAL; idx += 32) {
            int blk = idx / (4 * L.main_pw);
            int rem = idx - blk * (4 * L.main_pw);
            int sr = rem / L.main_pw;
            int ss = rem - sr * L.main_pw;
            int blk_w2_off = L.off_w2_c4 + blk * 4 * L.main_pw * SECOND;
            float sg = 0.0f;
            for (int r = 0; r < 4; ++r) {
                int d = (sr - r) & 3;
                const float* w_row = s_head + blk_w2_off + (d * L.main_pw + ss) * SECOND;
                const float* d2_row = &s_d2[wid][r * SECOND];
                #pragma unroll
                for (int jj = 0; jj < SECOND; ++jj) sg += d2_row[jj] * w_row[jj];
            }
            s_c4_g[wid][idx] = sg;
        }
        if constexpr (L.local_in > 0) {
            for (int idx = lane; idx < L.local_in * 4; idx += 32) {
                int r = idx / L.local_in;
                int ss = idx - r * L.local_in;
                const float* w_row = s_head + L.off_w2_loc + ss * SECOND;
                const float* d2_row = &s_d2[wid][r * SECOND];
                float sg = 0.0f;
                #pragma unroll
                for (int jj = 0; jj < SECOND; ++jj) sg += d2_row[jj] * w_row[jj];
                s_loc_g[wid][idx] = sg;
            }
        }
        __builtin_amdgcn_wave_barrier();

        // 7. Backward through Pairwise + clip_grad -> emb gradients & b1/w1_glob gradients
        auto scatter_emb = [&](int pat, int ch, float g0, float g1, float g2, float g3, bool mark_seen) {
            uint32_t idxs[4];
            uint8_t fls[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t raw = s_pat[wid][pat * 4 + r];
                if constexpr (L.d4_exact == 1) {
                    idxs[r] = mirror_idx[raw];
                    fls[r] = is_mir_flag[raw];
                } else {
                    idxs[r] = raw;
                }
            }
            float gs[4] = {g0, g1, g2, g3};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t st = bucket_off + idxs[r];
                if constexpr (L.d4_exact == 1) {
                    if (fls[r] == 1u) {
                        atomicAdd(&emb_grad[(size_t)st * L.emb_dim + (ch ^ 1)], gs[r]);
                    } else if (fls[r] == 2u) {
                        atomicAdd(&emb_grad[(size_t)st * L.emb_dim + ch], 0.5f * gs[r]);
                        atomicAdd(&emb_grad[(size_t)st * L.emb_dim + (ch ^ 1)], 0.5f * gs[r]);
                    } else {
                        atomicAdd(&emb_grad[(size_t)st * L.emb_dim + ch], gs[r]);
                    }
                } else {
                    atomicAdd(&emb_grad[(size_t)st * L.emb_dim + ch], gs[r]);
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
            atomicAdd(&s_hgrad[L.off_b1 + b1_idx], dsum);
            #pragma unroll
            for (int g = 0; g < L.n_glob; ++g) {
                atomicAdd(&s_hgrad[L.off_w1_glob + g * L.n_b1_total + b1_idx], dsum * s_glob[wid][g]);
            }
        };

        if constexpr (L.main_dim == 32) {
            const int pj = lane & 15;
            float dA[4], dB[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(preA[0][r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 16, 32);
                dA[r] = clip_grad(preA[0][r], s_c4_g[wid][r * 16 + pj] * hp);
            }
            if constexpr (ARCH_ID == 1 || ARCH_ID == 3) {
                for (int r = 0; r < 4; ++r) {
                    float h = fminf(fmaxf(preB[0][r], 0.0f), 1.0f);
                    float hp = __shfl_xor(h, 16, 32);
                    dB[r] = clip_grad(preB[0][r], s_loc_g[wid][r * L.local_in + pj] * hp);
                }
            }
            float bsum = (dA[0]+dA[1]+dA[2]+dA[3]) + (dB[0]+dB[1]+dB[2]+dB[3]);
            add_b1_glob_grad(lane, bsum);

            for (int pat = 0; pat < n_pat; ++pat) {
                float g0, g1, g2, g3;
                if constexpr (ARCH_ID == 0 || ARCH_ID == 2) {
                    g0 = dA[0]; g1 = dA[1]; g2 = dA[2]; g3 = dA[3];
                } else {
                    if (c_pat_slot[pat] == 0) {
                        g0 = dA[0] + dB[0]; g1 = dA[1] + dB[1]; g2 = dA[2] + dB[2]; g3 = dA[3] + dB[3];
                    } else {
                        g0 = dA[0] - dB[0]; g1 = dA[1] - dB[1]; g2 = dA[2] - dB[2]; g3 = dA[3] - dB[3];
                    }
                }
                scatter_emb(pat, lane, g0, g1, g2, g3, lane == 0);
            }
            if constexpr (ARCH_ID == 3) {
                int g4 = lane >> 3;
                int lch = lane & 7;
                int lpj = lane & 3;
                float dL[4];
                for (int r = 0; r < 4; ++r) {
                    float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                    float hp = __shfl_xor(h, 4, 32);
                    dL[r] = clip_grad(pre_loc[r], s_loc_g[wid][r * L.local_in + 16 + g4 * 4 + lpj] * hp);
                }
                add_b1_glob_grad(32 + lane, dL[0] + dL[1] + dL[2] + dL[3]);
                for (int pat = 0; pat < n_pat; ++pat) {
                    if (c_pat_grp4[pat] == g4) {
                        scatter_emb(pat, 32 + lch, dL[0], dL[1], dL[2], dL[3], false);
                    }
                }
            }
        } else {
            // main_dim == 48 (A4, B1, B2)
            auto pw48_bwd = [&](float p_arr[N_PASS][4], const float* src_g, int stride, int off, float out_d[N_PASS][4]) {
                for (int r = 0; r < 4; ++r) {
                    float h0 = fminf(fmaxf(p_arr[0][r], 0.0f), 1.0f); // ch 0..31
                    float h1 = fminf(fmaxf(p_arr[1][r], 0.0f), 1.0f); // ch 32..47 (lane 0..15)
                    // Partner for ch 0..23 is ch+24; partner for ch 24..47 is ch-24!
                    // Pass 0 (ch = lane, 0..31):
                    float p_lo0 = __shfl(h0, (lane + 24) & 31, 32);
                    float p_lo1 = __shfl(h1, (lane - 8) & 31, 32);
                    float p_lo = (lane < 8) ? p_lo0 : p_lo1;
                    float p_hi0 = __shfl(h0, (lane - 24) & 31, 32); // for lane 24..31 -> partner ch 0..7
                    float hp0 = (lane < 24) ? p_lo : p_hi0;
                    int pj0 = (lane < 24) ? lane : (lane - 24);
                    out_d[0][r] = clip_grad(p_arr[0][r], src_g[r * stride + off + pj0] * hp0);
                    // Pass 1 (ch = lane + 32, 32..47 for lane 0..15): partner is ch - 24 = lane + 8 (in h0!)
                    float hp1 = __shfl(h0, (lane + 8) & 31, 32);
                    int pj1 = (lane < 16) ? (lane + 8) : 0;
                    out_d[1][r] = (lane < 16) ? clip_grad(p_arr[1][r], src_g[r * stride + off + pj1] * hp1) : 0.0f;
                }
            };
            float dA[N_PASS][4], dB[N_PASS][4];
            if constexpr (ARCH_ID == 4) {
                pw48_bwd(preA, s_c4_g[wid], 24, 0, dA);
                pw48_bwd(preB, s_loc_g[wid], L.local_in, 0, dB);
                #pragma unroll
                for (int p = 0; p < N_PASS; ++p) {
                    int ch = lane + p * 32;
                    if (ch < 48) {
                        add_b1_glob_grad(ch, (dA[p][0]+dA[p][1]+dA[p][2]+dA[p][3]) + (dB[p][0]+dB[p][1]+dB[p][2]+dB[p][3]));
                        for (int pat = 0; pat < n_pat; ++pat) {
                            bool mark = (p == 0 && lane == 0);
                            if (c_pat_slot[pat] == 0) {
                                scatter_emb(pat, ch, dA[p][0]+dB[p][0], dA[p][1]+dB[p][1], dA[p][2]+dB[p][2], dA[p][3]+dB[p][3], mark);
                            } else {
                                scatter_emb(pat, ch, dA[p][0]-dB[p][0], dA[p][1]-dB[p][1], dA[p][2]-dB[p][2], dA[p][3]-dB[p][3], mark);
                            }
                        }
                    }
                }
            } else {
                // B1 (ARCH 5) & B2 (ARCH 6)
                pw48_bwd(preA, s_c4_g[wid], 24, 0, dA);       // S_card
                pw48_bwd(preB, s_c4_g[wid] + 96, 24, 0, dB);  // S_diag
                float dDc[N_PASS][4], dDd[N_PASS][4];
                if constexpr (ARCH_ID == 6) {
                    pw48_bwd(b2_dc, s_loc_g[wid], L.local_in, 0, dDc);   // D_card = c_edge - c_row
                    // Adjoint of s_loc[r][24+s] = 0.5*(pw_dd[r][s] + pw_dd[(r+3)&3][s]):
                    // dL/d(pw_dd[r_diag][s]) = 0.5*(s_loc_g[r_diag][24+s] + s_loc_g[(r_diag+1)&3][24+s])
                    float dd_g[4];
                    if (lane < 24) {
                        for (int r = 0; r < 4; ++r) {
                            dd_g[r] = 0.5f * (
                                s_loc_g[wid][r * L.local_in + 24 + lane] +
                                s_loc_g[wid][((r + 1) & 3) * L.local_in + 24 + lane]
                            );
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                    if (lane < 24) {
                        for (int r = 0; r < 4; ++r) {
                            s_loc_g[wid][r * L.local_in + 24 + lane] = dd_g[r];
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                    pw48_bwd(b2_dd, s_loc_g[wid], L.local_in, 24, dDd);  // D_diag = d_corner - d_line
                }
                #pragma unroll
                for (int p = 0; p < N_PASS; ++p) {
                    int ch = lane + p * 32;
                    if (ch < 48) {
                        float bc_sum = dA[p][0]+dA[p][1]+dA[p][2]+dA[p][3];
                        float bd_sum = dB[p][0]+dB[p][1]+dB[p][2]+dB[p][3];
                        if constexpr (ARCH_ID == 6) {
                            bc_sum += dDc[p][0]+dDc[p][1]+dDc[p][2]+dDc[p][3];
                            bd_sum += dDd[p][0]+dDd[p][1]+dDd[p][2]+dDd[p][3];
                        }
                        add_b1_glob_grad(ch, bc_sum);
                        add_b1_glob_grad(48 + ch, bd_sum);
                        for (int pat = 0; pat < n_pat; ++pat) {
                            bool mark = (p == 0 && lane == 0);
                            uint8_t sl = c_pat_slot[pat];
                            if (sl == 0) {
                                if constexpr (ARCH_ID == 6)
                                    scatter_emb(pat, ch, dA[p][0]-dDc[p][0], dA[p][1]-dDc[p][1], dA[p][2]-dDc[p][2], dA[p][3]-dDc[p][3], mark);
                                else
                                    scatter_emb(pat, ch, dA[p][0], dA[p][1], dA[p][2], dA[p][3], mark);
                            } else if (sl == 1) {
                                if constexpr (ARCH_ID == 6)
                                    scatter_emb(pat, ch, dA[p][0]+dDc[p][0], dA[p][1]+dDc[p][1], dA[p][2]+dDc[p][2], dA[p][3]+dDc[p][3], mark);
                                else
                                    scatter_emb(pat, ch, dA[p][0], dA[p][1], dA[p][2], dA[p][3], mark);
                            } else if (sl == 2) {
                                if constexpr (ARCH_ID == 6)
                                    scatter_emb(pat, ch, dB[p][0]-dDd[p][0], dB[p][1]-dDd[p][1], dB[p][2]-dDd[p][2], dB[p][3]-dDd[p][3], mark);
                                else
                                    scatter_emb(pat, ch, dB[p][0], dB[p][1], dB[p][2], dB[p][3], mark);
                            } else {
                                if constexpr (ARCH_ID == 6)
                                    scatter_emb(pat, ch, dB[p][0]+dDd[p][0], dB[p][1]+dDd[p][1], dB[p][2]+dDd[p][2], dB[p][3]+dDd[p][3], mark);
                                else
                                    scatter_emb(pat, ch, dB[p][0], dB[p][1], dB[p][2], dB[p][3], mark);
                            }
                        }
                    }
                }
            }
        }

        // 8. Skip embedding grad OR Linear table grad + mobility/bias grad
        if constexpr (L.skip_dim > 0) {
            if (lane < SKIP_DIM) {
                float sg = grad * s_head[L.off_skip_w + lane];
                const int skip_off = L.main_dim + L.local_dim;
                for (int pat = 0; pat < n_pat; ++pat) {
                    int r_end = (L.d4_exact && pat == 11) ? 2 : 4;
                    for (int r = 0; r < r_end; ++r) {
                        uint32_t raw = s_pat[wid][pat * 4 + r];
                        uint32_t st = L.d4_exact ? mirror_idx[raw] : raw;
                        atomicAdd(&emb_grad[(size_t)(bucket_off + st) * L.emb_dim + skip_off + lane], sg);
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
        } else {
            if (lane < n_pat) {
                int pat = lane;
                uint32_t idxs[4] = {
                    mirror_idx[s_pat[wid][pat * 4 + 0]],
                    mirror_idx[s_pat[wid][pat * 4 + 1]],
                    mirror_idx[s_pat[wid][pat * 4 + 2]],
                    mirror_idx[s_pat[wid][pat * 4 + 3]]
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t idx = idxs[r];
                    bool dup = false;
                    for (int prev = 0; prev < r; ++prev) if (idxs[prev] == idx) dup = true;
                    if (dup) continue;
                    uint32_t times = 1u;
                    for (int nxt = r + 1; nxt < 4; ++nxt) if (idxs[nxt] == idx) times += 1u;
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

    __syncthreads();
    float* __restrict__ hgrad = head_grad + (size_t)gid * L.head_len;
    for (int i = tid; i < L.head_len; i += B_WG * 32) {
        float v = s_hgrad[i];
        if (v != 0.0f) atomicAdd(&hgrad[i], v);
    }
    if (tid < 4) atomicAdd(&group_stats[gid * 4 + tid], s_wg_stats[tid]);
}

// Sparse AdamW for embeddings of any width emb_dim <= 64 (uses 64 threads = 2 Wave32s)
__global__ void __launch_bounds__(64, 8) plan_ab_update_emb_adamw_kernel(
    uint32_t weight_count,
    int emb_dim,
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
        if (k < emb_dim) {
            size_t off = (size_t)state * emb_dim + k;
            float gj = emb_grad[off] / (float)hits;
            float m = B1 * emb_m[off] + (1.0f - B1) * gj;
            float v = B2 * emb_v[off] + (1.0f - B2) * gj * gj;
            float step = (m / c1) / (sqrtf(v / c2) + 1e-8f);
            float e = emb[off] * decay_mul - lr * step;
            emb[off] = fminf(fmaxf(e, -1.0f), 1.0f);
            emb_m[off] = m;
            emb_v[off] = v;
            emb_grad[off] = 0.0f;
        }
        __syncthreads();
        if (k == 0) {
            emb_step[state] = step_n;
            emb_hits[state] = 0u;
        }
    }
}

__global__ void plan_ab_update_lin_adagrad_kernel(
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

// Enforce exact D4 weight tying on phase head (for B1 & B2) after each AdamW step!
__device__ void enforce_d4_head_tying(float* h, const HeadLayout& L) {
    // 1. W1_glob & b1: tie pairs (2k, 2k+1)
    for (int i = threadIdx.x; i < L.off_w2_c4; i += blockDim.x) {
        if ((i & 1) == 0) {
            float avg = 0.5f * (h[i] + h[i + 1]);
            h[i] = avg;
            h[i + 1] = avg;
        }
    }
    // 2. W2_c4:
    //    blk=0 (Card): (d, s, j) <-> ((4-d)&3, s^1, j^1)
    //    blk=1 (Diag): (d, s, j) <-> (3-d, s^1, j^1)
    int w2_per_blk = 4 * L.main_pw * SECOND;
    for (int idx = threadIdx.x; idx < L.n_c4_blocks * w2_per_blk; idx += blockDim.x) {
        int blk = idx / w2_per_blk;
        int rem = idx - blk * w2_per_blk;
        int d = rem / (L.main_pw * SECOND);
        int rem2 = rem - d * (L.main_pw * SECOND);
        int s = rem2 / SECOND;
        int j = rem2 - s * SECOND;
        int md = (blk == 0) ? ((4 - d) & 3) : (3 - d);
        int midx = blk * w2_per_blk + (md * L.main_pw + (s ^ 1)) * SECOND + (j ^ 1);
        if (idx < midx) {
            float avg = 0.5f * (h[L.off_w2_c4 + idx] + h[L.off_w2_c4 + midx]);
            h[L.off_w2_c4 + idx] = avg;
            h[L.off_w2_c4 + midx] = avg;
        }
    }
    // 3. W2_loc (B2: s=0..23 is D_card (same-dir -> s^1, j^1); s=24..47 is D_diag: wait!
    //    Under H, diag r=0 (A1) maps to diag r=3 (H1), so D_diag at r=0 is NOT fixed by H!
    //    In B2, D_diag at local s=24..47 reads diag[r] which maps to diag[3-r] under H!
    //    Therefore for exact D4 on D_diag, we either connect BOTH adjacent corners (r and (r+3)&3) OR
    //    tie D_card (s^1, j^1) and tie D_diag via C4-D4 on d=0,3!
    //    Wait: check D_diag[r]: at r=0 (top edge), diag[0]=A1 and diag[3]=H1! Under H, r=0 stays 0, A1<->H1!
    //    In B2 forward, we read s_loc[r][24..48] = D_diag[r] only -> under H, s_loc[0] becomes D_diag[3], NOT D_diag[0]!
    //    GREAT CATCH! We'll fix B2 D_diag to read D_diag[r] + D_diag[(r+3)&3] (sum of the 2 corners of edge r) OR tie via d=0,3 in W2_c4!
    //    Wait: even simpler & exact: in B2, put D_diag into a 3rd C4-D4 block OR connect s_loc[r][24..48] with D_diag[r] AND D_diag[(r+3)&3] mirrored!
    for (int idx = threadIdx.x; idx < L.local_in * SECOND; idx += blockDim.x) {
        int s = idx / SECOND;
        int j = idx - s * SECOND;
        int midx = (s ^ 1) * SECOND + (j ^ 1);
        if (idx < midx) {
            float avg = 0.5f * (h[L.off_w2_loc + idx] + h[L.off_w2_loc + midx]);
            h[L.off_w2_loc + idx] = avg;
            h[L.off_w2_loc + midx] = avg;
        }
    }
    // 4. b2 & out: tie (2j, 2j+1)
    if (threadIdx.x < 8) {
        int j2 = threadIdx.x * 2;
        float ab = 0.5f * (h[L.off_b2 + j2] + h[L.off_b2 + j2 + 1]);
        h[L.off_b2 + j2] = ab; h[L.off_b2 + j2 + 1] = ab;
        float ao = 0.5f * (h[L.off_out + j2] + h[L.off_out + j2 + 1]);
        h[L.off_out + j2] = ao; h[L.off_out + j2 + 1] = ao;
    }
}

__global__ void plan_ab_update_heads_kernel(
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
    const HeadLayout L = make_layout(arch_id);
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
        if (i < L.off_b1) {
            w = fminf(fmaxf(w, -127.0f / 64.0f), 127.0f / 64.0f);
        } else if (i < L.off_out) {
            w = fminf(fmaxf(w, -15.0f), 15.0f);
        }
        h[i] = w;
    }
    __syncthreads();
    if (L.d4_exact) {
        enforce_d4_head_tying(h, L);
        __syncthreads();
    }

    if (threadIdx.x < MOB_COUNT) {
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
            mob_grad[mslot] = 0.0f; mob_g2[mslot] = 0.0f; mob_hits[mslot] = 0u;
        }
    }
    if (threadIdx.x == 0) {
        head_step[phase] = step_n;
        float st0 = group_stats[gid * 4 + 0];
        float st1 = group_stats[gid * 4 + 1];
        float st2 = group_stats[gid * 4 + 2];
        float st3 = group_stats[gid * 4 + 3];
        group_stats[gid * 4 + 0] = 0.0f; group_stats[gid * 4 + 1] = 0.0f;
        group_stats[gid * 4 + 2] = 0.0f; group_stats[gid * 4 + 3] = 0.0f;
        atomicAdd(&metrics[0], (double)st0);
        atomicAdd(&metrics[1], (double)st1);
        atomicAdd(&metrics[2], (double)st3);
        phase_out_sum[phase] += (double)st2;
        phase_out_cnt[phase] += (uint64_t)st3;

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
            bias_grad[phase] = 0.0f; bias_g2[phase] = 0.0f; bias_hits[phase] = 0u;
        }
    }
}

// Fast GPU batch evaluation kernel (supports both FP32 and exact i8 + Pairwise Q8 0..255!)
template<int ARCH_ID>
__global__ void __launch_bounds__(128, 2) plan_ab_eval_kernel(
    int n,
    uint32_t phase,
    uint32_t weight_count,
    int quant_q8,
    const RawRecord* __restrict__ records,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ lin_w,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ out_preds
) {
    constexpr HeadLayout L = make_layout(ARCH_ID);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int rec_idx = blockIdx.x * B_WG + wid;
    const uint32_t bucket = (phase / 10u < (uint32_t)BUCKETS) ? (phase / 10u) : (uint32_t)(BUCKETS - 1);
    const uint32_t bucket_off = bucket * weight_count;
    const uint32_t phase_lin_off = phase * weight_count;

    __shared__ float s_head[L.head_len];
    __shared__ uint32_t s_pat[B_WG][MAX_FEAT];
    __shared__ float s_glob[B_WG][MAX_GLOB];
    __shared__ uint32_t s_mob[B_WG];
    constexpr int C4_TOTAL = L.n_c4_blocks * 4 * L.main_pw;
    constexpr int LOC_TOTAL = (L.local_in > 0 ? L.local_in * 4 : 1);
    __shared__ float s_c4[B_WG][C4_TOTAL];
    __shared__ float s_loc[B_WG][LOC_TOTAL];
    __shared__ float s_dc[B_WG][4 * 48];
    __shared__ float s_dd[B_WG][4 * 48];

    const float* __restrict__ g_head = heads + (size_t)phase * L.head_len;
    for (int i = tid; i < L.head_len; i += B_WG * 32) s_head[i] = g_head[i];
    __syncthreads();
    if (rec_idx >= n) return;

    const RawRecord rec = records[rec_idx];
    const uint64_t p_bits = rec.player;
    const uint64_t o_bits = rec.opponent;
    const int n_pat = c_n_patterns;
    const int n_feat = c_n_features;

    for (int f = lane; f < n_feat; f += 32) {
        s_pat[wid][f] = extract_feat_gpu(p_bits, o_bits, f >> 2, f & 3);
    }
    if (lane == 0) compute_globals_gpu(p_bits, o_bits, L.n_glob, s_mob[wid], s_glob[wid]);
    __builtin_amdgcn_wave_barrier();

    auto q_emb = [&](uint32_t raw, int ch) -> float {
        return quant_q8
            ? load_emb_ch_i8(emb, bucket_off, L.emb_dim, raw, ch, L.d4_exact == 1, mirror_idx, is_mir_flag)
            : load_emb_ch(emb, bucket_off, L.emb_dim, raw, ch, L.d4_exact == 1, mirror_idx, is_mir_flag);
    };

    float add_pred = 0.0f;
    if constexpr (L.use_lin == 1) {
        float lp = 0.0f;
        for (int f = lane; f < n_feat; f += 32) {
            float w = lin_w[phase_lin_off + mirror_idx[s_pat[wid][f]]];
            if (quant_q8) w = rintf(w * 128.0f) * (1.0f / 128.0f);
            lp += w;
        }
        if (lane == 0) {
            float mw = mob_w[phase * MOB_COUNT + s_mob[wid]];
            float bw = bias_w[phase];
            if (quant_q8) {
                mw = rintf(mw * 128.0f) * (1.0f / 128.0f);
                bw = rintf(bw * 128.0f) * (1.0f / 128.0f);
            }
            lp += mw + bw;
        }
        add_pred = wave32_sum(lp);
    } else {
        float sp = 0.0f;
        if (lane < SKIP_DIM) {
            float sa = 0.0f;
            const int skip_off = L.main_dim + L.local_dim;
            for (int pat = 0; pat < n_pat; ++pat) {
                int r_end = (L.d4_exact && pat == 11) ? 2 : 4;
                for (int r = 0; r < r_end; ++r) {
                    uint32_t raw = s_pat[wid][pat * 4 + r];
                    uint32_t st = L.d4_exact ? mirror_idx[raw] : raw;
                    float v = emb[(size_t)(bucket_off + st) * L.emb_dim + skip_off + lane];
                    if (quant_q8) v = fminf(fmaxf(rintf(fminf(fmaxf(v, -1.0f), 1.0f) * 128.0f), -127.0f), 127.0f) * (1.0f / 128.0f);
                    sa += v;
                }
            }
            sp = sa * s_head[L.off_skip_w + lane];
        } else if (lane == 8) {
            float mw = mob_w[phase * MOB_COUNT + s_mob[wid]];
            float bw = bias_w[phase];
            if (quant_q8) {
                mw = rintf(mw * 128.0f) * (1.0f / 128.0f);
                bw = rintf(bw * 128.0f) * (1.0f / 128.0f);
            }
            sp = mw + bw;
        }
        add_pred = wave32_sum(sp);
    }

    auto calc_base = [&](int b1_idx) -> float {
        float b = s_head[L.off_b1 + b1_idx];
        #pragma unroll
        for (int g = 0; g < L.n_glob; ++g) b += s_glob[wid][g] * s_head[L.off_w1_glob + g * L.n_b1_total + b1_idx];
        return b;
    };

    auto q_pw = [&](float prod) -> float {
        if (!quant_q8) return prod;
        float q = rintf(prod * 256.0f);
        if (q > 255.0f) q = 255.0f;
        return q * (1.0f / 256.0f);
    };

    constexpr int N_PASS = (L.main_dim <= 32) ? 1 : 2;
    float preA[N_PASS][4], preB[N_PASS][4], pre_loc[4];
    #pragma unroll
    for (int p = 0; p < N_PASS; ++p) {
        int ch = lane + p * 32;
        if (ch < L.main_dim) {
            if constexpr (ARCH_ID == 0 || ARCH_ID == 2) {
                float bk = calc_base(ch);
                float s0=bk,s1=bk,s2=bk,s3=bk;
                for (int pat = 0; pat < n_pat; ++pat) {
                    s0 += q_emb(s_pat[wid][pat*4+0], ch); s1 += q_emb(s_pat[wid][pat*4+1], ch);
                    s2 += q_emb(s_pat[wid][pat*4+2], ch); s3 += q_emb(s_pat[wid][pat*4+3], ch);
                }
                preA[p][0]=s0; preA[p][1]=s1; preA[p][2]=s2; preA[p][3]=s3;
            } else if constexpr (ARCH_ID == 1 || ARCH_ID == 3 || ARCH_ID == 4) {
                float a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    if (c_pat_slot[pat] == 0) { a0+=v0; a1+=v1; a2+=v2; a3+=v3; }
                    else { b0+=v0; b1+=v1; b2+=v2; b3+=v3; }
                }
                float bk = calc_base(ch);
                preA[p][0]=a0+b0+bk; preA[p][1]=a1+b1+bk; preA[p][2]=a2+b2+bk; preA[p][3]=a3+b3+bk;
                preB[p][0]=a0-b0+bk; preB[p][1]=a1-b1+bk; preB[p][2]=a2-b2+bk; preB[p][3]=a3-b3+bk;
            } else {
                float c0a=0,c1a=0,c2a=0,c3a=0, c0b=0,c1b=0,c2b=0,c3b=0;
                float d0a=0,d1a=0,d2a=0,d3a=0, d0b=0,d1b=0,d2b=0,d3b=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    uint8_t sl = c_pat_slot[pat];
                    if (sl == 0) { c0a+=v0; c1a+=v1; c2a+=v2; c3a+=v3; }
                    else if (sl == 1) { c0b+=v0; c1b+=v1; c2b+=v2; c3b+=v3; }
                    else if (sl == 2) { d0a+=v0; d1a+=v1; d2a+=v2; d3a+=v3; }
                    else { d0b+=v0; d1b+=v1; d2b+=v2; d3b+=v3; }
                }
                float bk_c = calc_base(ch), bk_d = calc_base(48 + ch);
                preA[p][0]=c0a+c0b+bk_c; preA[p][1]=c1a+c1b+bk_c; preA[p][2]=c2a+c2b+bk_c; preA[p][3]=c3a+c3b+bk_c;
                preB[p][0]=d0a+d0b+bk_d; preB[p][1]=d1a+d1b+bk_d; preB[p][2]=d2a+d2b+bk_d; preB[p][3]=d3a+d3b+bk_d;
                if constexpr (ARCH_ID == 6) {
                    s_dc[wid][0*48+ch]=c0b-c0a+bk_c; s_dc[wid][1*48+ch]=c1b-c1a+bk_c;
                    s_dc[wid][2*48+ch]=c2b-c2a+bk_c; s_dc[wid][3*48+ch]=c3b-c3a+bk_c;
                    s_dd[wid][0*48+ch]=d0b-d0a+bk_d; s_dd[wid][1*48+ch]=d1b-d1a+bk_d;
                    s_dd[wid][2*48+ch]=d2b-d2a+bk_d; s_dd[wid][3*48+ch]=d3b-d3a+bk_d;
                }
            }
        }
    }
    if constexpr (ARCH_ID == 3) {
        int g4 = lane >> 3, lch = lane & 7;
        float bk = calc_base(32 + lane);
        float l0=bk,l1=bk,l2=bk,l3=bk;
        for (int pat = 0; pat < n_pat; ++pat) {
            if (c_pat_grp4[pat] == g4) {
                l0 += q_emb(s_pat[wid][pat*4+0], 32+lch); l1 += q_emb(s_pat[wid][pat*4+1], 32+lch);
                l2 += q_emb(s_pat[wid][pat*4+2], 32+lch); l3 += q_emb(s_pat[wid][pat*4+3], 32+lch);
            }
        }
        pre_loc[0]=l0; pre_loc[1]=l1; pre_loc[2]=l2; pre_loc[3]=l3;
    }
    __builtin_amdgcn_wave_barrier();

    if constexpr (L.main_dim == 32) {
        for (int r = 0; r < 4; ++r) {
            float h = fminf(fmaxf(preA[0][r], 0.0f), 1.0f);
            float hp = __shfl_xor(h, 16, 32);
            if (lane < 16) s_c4[wid][r * 16 + lane] = q_pw(h * hp);
        }
        if constexpr (ARCH_ID == 1 || ARCH_ID == 3) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(preB[0][r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 16, 32);
                if (lane < 16) s_loc[wid][r * L.local_in + lane] = q_pw(h * hp);
            }
        }
        if constexpr (ARCH_ID == 3) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 4, 32);
                if ((lane & 7) < 4) s_loc[wid][r * L.local_in + 16 + (lane >> 3) * 4 + (lane & 3)] = q_pw(h * hp);
            }
        }
    } else {
        auto emit_pw48 = [&](float p_arr[N_PASS][4], float* dst, int dst_stride, int dst_off) {
            for (int r = 0; r < 4; ++r) {
                float h0 = fminf(fmaxf(p_arr[0][r], 0.0f), 1.0f);
                float h1 = fminf(fmaxf(p_arr[1][r], 0.0f), 1.0f);
                float hi0 = __shfl(h0, (lane + 24) & 31, 32);
                float hi1 = __shfl(h1, (lane - 8) & 31, 32);
                float hp = (lane < 8) ? hi0 : hi1;
                if (lane < 24) dst[r * dst_stride + dst_off + lane] = q_pw(h0 * hp);
            }
        };
        if constexpr (ARCH_ID == 4) {
            emit_pw48(preA, s_c4[wid], 24, 0);
            emit_pw48(preB, s_loc[wid], L.local_in, 0);
        } else {
            emit_pw48(preA, s_c4[wid], 24, 0);
            emit_pw48(preB, s_c4[wid] + 96, 24, 0);
            if constexpr (ARCH_ID == 6) {
                float pw_dd[4];
                for (int r = 0; r < 4; ++r) {
                    if (lane < 24) {
                        float hc0 = fminf(fmaxf(s_dc[wid][r*48+lane], 0.0f), 1.0f);
                        float hc1 = fminf(fmaxf(s_dc[wid][r*48+lane+24], 0.0f), 1.0f);
                        s_loc[wid][r * L.local_in + lane] = q_pw(hc0 * hc1);
                        float hd0 = fminf(fmaxf(s_dd[wid][r*48+lane], 0.0f), 1.0f);
                        float hd1 = fminf(fmaxf(s_dd[wid][r*48+lane+24], 0.0f), 1.0f);
                        pw_dd[r] = q_pw(hd0 * hd1);
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    if (lane < 24) {
                        s_loc[wid][r * L.local_in + 24 + lane] = 0.5f * (pw_dd[r] + pw_dd[(r + 3) & 3]);
                    }
                }
            }
        }
    }
    __builtin_amdgcn_wave_barrier();

    const int j = lane & 15;
    const int r_a = (lane >> 4) * 2;
    const int r_b = r_a + 1;
    const float b2_j = s_head[L.off_b2 + j];
    float p2_a = b2_j, p2_b = b2_j;
    for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
        const int blk_src_off = blk * 4 * L.main_pw;
        const int blk_w2_off = L.off_w2_c4 + blk * 4 * L.main_pw * SECOND;
        for (int d = 0; d < 4; ++d) {
            const int src_a = blk_src_off + ((d + r_a) & 3) * L.main_pw;
            const int src_b = blk_src_off + ((d + r_b) & 3) * L.main_pw;
            const int w_base = blk_w2_off + d * L.main_pw * SECOND + j;
            #pragma unroll
            for (int s = 0; s < L.main_pw; ++s) {
                float w = s_head[w_base + s * SECOND];
                p2_a += s_c4[wid][src_a + s] * w;
                p2_b += s_c4[wid][src_b + s] * w;
            }
        }
    }
    if constexpr (L.local_in > 0) {
        for (int s = 0; s < L.local_in; ++s) {
            float w = s_head[L.off_w2_loc + s * SECOND + j];
            p2_a += s_loc[wid][r_a * L.local_in + s] * w;
            p2_b += s_loc[wid][r_b * L.local_in + s] * w;
        }
    }
    const float nn_out = wave32_sum((screlu(p2_a) + screlu(p2_b)) * s_head[L.off_out + j]) + s_head[L.off_bias];
    if (lane == 0) out_preds[rec_idx] = add_pred + nn_out;
}

// Verification kernel: extract features + globals on GPU for CPU bit-exact check
__global__ void plan_ab_verify_features_kernel(
    int n,
    int n_glob,
    const uint64_t* __restrict__ players,
    const uint64_t* __restrict__ opps,
    uint32_t* __restrict__ out_pats,
    uint32_t* __restrict__ out_mob,
    float* __restrict__ out_globs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t p = players[idx];
    uint64_t o = opps[idx];
    int n_feat = c_n_features;
    for (int f = 0; f < n_feat; ++f) {
        out_pats[(size_t)idx * n_feat + f] = extract_feat_gpu(p, o, f >> 2, f & 3);
    }
    uint32_t mob = 0;
    float g[MAX_GLOB];
    compute_globals_gpu(p, o, n_glob, mob, g);
    out_mob[idx] = mob;
    for (int k = 0; k < n_glob; ++k) out_globs[(size_t)idx * n_glob + k] = g[k];
}

// Endgame lightweight ordering feature extraction kernel (for Ord-1, Ord-2, Ord-3 comparison at empties==14)
// Outputs per board (stride = ord_stride):
//   [0]                 : add_pred (linear sum for A0..A3, or 0 for A4/B1/B2)
//   [1 .. 1+emb_dim]    : sum of quantized i8 embeddings over all features (last 8 are skip for A4/B1/B2)
//   [1+emb_dim .. +pw_d]: sum over r=0..3 of Q8 Pairwise features (n_c4_blocks*main_pw + local_in)
//   [last 11]           : all 11 global features
template<int ARCH_ID>
__global__ void __launch_bounds__(128, 2) plan_ab_extract_ord_kernel(
    int n,
    uint32_t phase,
    uint32_t weight_count,
    int ord_stride,
    const RawRecord* __restrict__ records,
    const uint32_t* __restrict__ mirror_idx,
    const uint8_t* __restrict__ is_mir_flag,
    const float* __restrict__ emb,
    const float* __restrict__ heads,
    const float* __restrict__ lin_w,
    const float* __restrict__ mob_w,
    const float* __restrict__ bias_w,
    float* __restrict__ out_feats
) {
    constexpr HeadLayout L = make_layout(ARCH_ID);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int rec_idx = blockIdx.x * B_WG + wid;
    const uint32_t bucket = (phase / 10u < (uint32_t)BUCKETS) ? (phase / 10u) : (uint32_t)(BUCKETS - 1);
    const uint32_t bucket_off = bucket * weight_count;
    const uint32_t phase_lin_off = phase * weight_count;

    __shared__ float s_head[L.head_len];
    __shared__ uint32_t s_pat[B_WG][MAX_FEAT];
    __shared__ float s_glob[B_WG][MAX_GLOB];
    __shared__ uint32_t s_mob[B_WG];
    constexpr int C4_TOTAL = L.n_c4_blocks * 4 * L.main_pw;
    constexpr int LOC_TOTAL = (L.local_in > 0 ? L.local_in * 4 : 1);
    __shared__ float s_c4[B_WG][C4_TOTAL];
    __shared__ float s_loc[B_WG][LOC_TOTAL];
    __shared__ float s_dc[B_WG][4 * 48];
    __shared__ float s_dd[B_WG][4 * 48];

    const float* __restrict__ g_head = heads + (size_t)phase * L.head_len;
    for (int i = tid; i < L.head_len; i += B_WG * 32) s_head[i] = g_head[i];
    __syncthreads();
    if (rec_idx >= n) return;

    const RawRecord rec = records[rec_idx];
    const uint64_t p_bits = rec.player;
    const uint64_t o_bits = rec.opponent;
    const int n_pat = c_n_patterns;
    const int n_feat = c_n_features;
    float* dst = out_feats + (size_t)rec_idx * ord_stride;

    for (int f = lane; f < n_feat; f += 32) {
        s_pat[wid][f] = extract_feat_gpu(p_bits, o_bits, f >> 2, f & 3);
    }
    if (lane == 0) compute_globals_gpu(p_bits, o_bits, MAX_GLOB, s_mob[wid], s_glob[wid]);
    __builtin_amdgcn_wave_barrier();

    auto q_emb = [&](uint32_t raw, int ch) -> float {
        return load_emb_ch_i8(emb, bucket_off, L.emb_dim, raw, ch, L.d4_exact == 1, mirror_idx, is_mir_flag);
    };
    auto q_pw = [&](float prod) -> float {
        float q = rintf(prod * 256.0f);
        if (q > 255.0f) q = 255.0f;
        return q * (1.0f / 256.0f);
    };

    // [0]: linear pred (A0..A3) or mob+bias (A4/B1/B2)
    float lin_p = 0.0f;
    if constexpr (L.use_lin == 1) {
        for (int f = lane; f < n_feat; f += 32) {
            float w = lin_w[phase_lin_off + mirror_idx[s_pat[wid][f]]];
            lin_p += rintf(w * 128.0f) * (1.0f / 128.0f);
        }
        if (lane == 0) {
            lin_p += rintf(mob_w[phase * MOB_COUNT + s_mob[wid]] * 128.0f) * (1.0f / 128.0f);
            lin_p += rintf(bias_w[phase] * 128.0f) * (1.0f / 128.0f);
        }
        lin_p = wave32_sum(lin_p);
    } else {
        if (lane == 0) {
            lin_p = rintf(mob_w[phase * MOB_COUNT + s_mob[wid]] * 128.0f) * (1.0f / 128.0f)
                  + rintf(bias_w[phase] * 128.0f) * (1.0f / 128.0f);
        }
    }
    if (lane == 0) dst[0] = lin_p;

    // [1 .. 1+emb_dim]: sum of i8 embeddings across all active features
    for (int ch = lane; ch < L.emb_dim; ch += 32) {
        float s_val = 0.0f;
        bool is_skip = (L.skip_dim > 0) && (ch >= L.main_dim + L.local_dim);
        for (int pat = 0; pat < n_pat; ++pat) {
            int r_end = (is_skip && L.d4_exact && pat == 11) ? 2 : 4;
            for (int r = 0; r < r_end; ++r) {
                uint32_t raw = s_pat[wid][pat * 4 + r];
                if (is_skip) {
                    uint32_t st = L.d4_exact ? mirror_idx[raw] : raw;
                    float v = emb[(size_t)(bucket_off + st) * L.emb_dim + ch];
                    s_val += fminf(fmaxf(rintf(fminf(fmaxf(v, -1.0f), 1.0f) * 128.0f), -127.0f), 127.0f) * (1.0f / 128.0f);
                } else {
                    s_val += q_emb(raw, ch);
                }
            }
        }
        dst[1 + ch] = s_val;
    }

    // Pairwise activations (same as eval kernel)
    auto calc_base = [&](int b1_idx) -> float {
        float b = s_head[L.off_b1 + b1_idx];
        #pragma unroll
        for (int g = 0; g < L.n_glob; ++g) b += s_glob[wid][g] * s_head[L.off_w1_glob + g * L.n_b1_total + b1_idx];
        return b;
    };
    constexpr int N_PASS = (L.main_dim <= 32) ? 1 : 2;
    float preA[N_PASS][4], preB[N_PASS][4], pre_loc[4];
    #pragma unroll
    for (int p = 0; p < N_PASS; ++p) {
        int ch = lane + p * 32;
        if (ch < L.main_dim) {
            if constexpr (ARCH_ID == 0 || ARCH_ID == 2) {
                float bk = calc_base(ch);
                float s0=bk,s1=bk,s2=bk,s3=bk;
                for (int pat = 0; pat < n_pat; ++pat) {
                    s0 += q_emb(s_pat[wid][pat*4+0], ch); s1 += q_emb(s_pat[wid][pat*4+1], ch);
                    s2 += q_emb(s_pat[wid][pat*4+2], ch); s3 += q_emb(s_pat[wid][pat*4+3], ch);
                }
                preA[p][0]=s0; preA[p][1]=s1; preA[p][2]=s2; preA[p][3]=s3;
            } else if constexpr (ARCH_ID == 1 || ARCH_ID == 3 || ARCH_ID == 4) {
                float a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    if (c_pat_slot[pat] == 0) { a0+=v0; a1+=v1; a2+=v2; a3+=v3; }
                    else { b0+=v0; b1+=v1; b2+=v2; b3+=v3; }
                }
                float bk = calc_base(ch);
                preA[p][0]=a0+b0+bk; preA[p][1]=a1+b1+bk; preA[p][2]=a2+b2+bk; preA[p][3]=a3+b3+bk;
                preB[p][0]=a0-b0+bk; preB[p][1]=a1-b1+bk; preB[p][2]=a2-b2+bk; preB[p][3]=a3-b3+bk;
            } else {
                float c0a=0,c1a=0,c2a=0,c3a=0, c0b=0,c1b=0,c2b=0,c3b=0;
                float d0a=0,d1a=0,d2a=0,d3a=0, d0b=0,d1b=0,d2b=0,d3b=0;
                for (int pat = 0; pat < n_pat; ++pat) {
                    float v0=q_emb(s_pat[wid][pat*4+0], ch), v1=q_emb(s_pat[wid][pat*4+1], ch);
                    float v2=q_emb(s_pat[wid][pat*4+2], ch), v3=q_emb(s_pat[wid][pat*4+3], ch);
                    uint8_t sl = c_pat_slot[pat];
                    if (sl == 0) { c0a+=v0; c1a+=v1; c2a+=v2; c3a+=v3; }
                    else if (sl == 1) { c0b+=v0; c1b+=v1; c2b+=v2; c3b+=v3; }
                    else if (sl == 2) { d0a+=v0; d1a+=v1; d2a+=v2; d3a+=v3; }
                    else { d0b+=v0; d1b+=v1; d2b+=v2; d3b+=v3; }
                }
                float bk_c = calc_base(ch), bk_d = calc_base(48 + ch);
                preA[p][0]=c0a+c0b+bk_c; preA[p][1]=c1a+c1b+bk_c; preA[p][2]=c2a+c2b+bk_c; preA[p][3]=c3a+c3b+bk_c;
                preB[p][0]=d0a+d0b+bk_d; preB[p][1]=d1a+d1b+bk_d; preB[p][2]=d2a+d2b+bk_d; preB[p][3]=d3a+d3b+bk_d;
                if constexpr (ARCH_ID == 6) {
                    s_dc[wid][0*48+ch]=c0b-c0a+bk_c; s_dc[wid][1*48+ch]=c1b-c1a+bk_c;
                    s_dc[wid][2*48+ch]=c2b-c2a+bk_c; s_dc[wid][3*48+ch]=c3b-c3a+bk_c;
                    s_dd[wid][0*48+ch]=d0b-d0a+bk_d; s_dd[wid][1*48+ch]=d1b-d1a+bk_d;
                    s_dd[wid][2*48+ch]=d2b-d2a+bk_d; s_dd[wid][3*48+ch]=d3b-d3a+bk_d;
                }
            }
        }
    }
    if constexpr (ARCH_ID == 3) {
        int g4 = lane >> 3, lch = lane & 7;
        float bk = calc_base(32 + lane);
        float l0=bk,l1=bk,l2=bk,l3=bk;
        for (int pat = 0; pat < n_pat; ++pat) {
            if (c_pat_grp4[pat] == g4) {
                l0 += q_emb(s_pat[wid][pat*4+0], 32+lch); l1 += q_emb(s_pat[wid][pat*4+1], 32+lch);
                l2 += q_emb(s_pat[wid][pat*4+2], 32+lch); l3 += q_emb(s_pat[wid][pat*4+3], 32+lch);
            }
        }
        pre_loc[0]=l0; pre_loc[1]=l1; pre_loc[2]=l2; pre_loc[3]=l3;
    }
    __builtin_amdgcn_wave_barrier();

    if constexpr (L.main_dim == 32) {
        for (int r = 0; r < 4; ++r) {
            float h = fminf(fmaxf(preA[0][r], 0.0f), 1.0f);
            float hp = __shfl_xor(h, 16, 32);
            if (lane < 16) s_c4[wid][r * 16 + lane] = q_pw(h * hp);
        }
        if constexpr (ARCH_ID == 1 || ARCH_ID == 3) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(preB[0][r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 16, 32);
                if (lane < 16) s_loc[wid][r * L.local_in + lane] = q_pw(h * hp);
            }
        }
        if constexpr (ARCH_ID == 3) {
            for (int r = 0; r < 4; ++r) {
                float h = fminf(fmaxf(pre_loc[r], 0.0f), 1.0f);
                float hp = __shfl_xor(h, 4, 32);
                if ((lane & 7) < 4) s_loc[wid][r * L.local_in + 16 + (lane >> 3) * 4 + (lane & 3)] = q_pw(h * hp);
            }
        }
    } else {
        auto emit_pw48 = [&](float p_arr[N_PASS][4], float* dst_p, int dst_stride, int dst_off) {
            for (int r = 0; r < 4; ++r) {
                float h0 = fminf(fmaxf(p_arr[0][r], 0.0f), 1.0f);
                float h1 = fminf(fmaxf(p_arr[1][r], 0.0f), 1.0f);
                float hi0 = __shfl(h0, (lane + 24) & 31, 32);
                float hi1 = __shfl(h1, (lane - 8) & 31, 32);
                float hp = (lane < 8) ? hi0 : hi1;
                if (lane < 24) dst_p[r * dst_stride + dst_off + lane] = q_pw(h0 * hp);
            }
        };
        if constexpr (ARCH_ID == 4) {
            emit_pw48(preA, s_c4[wid], 24, 0);
            emit_pw48(preB, s_loc[wid], L.local_in, 0);
        } else {
            emit_pw48(preA, s_c4[wid], 24, 0);
            emit_pw48(preB, s_c4[wid] + 96, 24, 0);
            if constexpr (ARCH_ID == 6) {
                float pw_dd[4];
                for (int r = 0; r < 4; ++r) {
                    if (lane < 24) {
                        float hc0 = fminf(fmaxf(s_dc[wid][r*48+lane], 0.0f), 1.0f);
                        float hc1 = fminf(fmaxf(s_dc[wid][r*48+lane+24], 0.0f), 1.0f);
                        s_loc[wid][r * L.local_in + lane] = q_pw(hc0 * hc1);
                        float hd0 = fminf(fmaxf(s_dd[wid][r*48+lane], 0.0f), 1.0f);
                        float hd1 = fminf(fmaxf(s_dd[wid][r*48+lane+24], 0.0f), 1.0f);
                        pw_dd[r] = q_pw(hd0 * hd1);
                    }
                }
                for (int r = 0; r < 4; ++r) {
                    if (lane < 24) s_loc[wid][r * L.local_in + 24 + lane] = 0.5f * (pw_dd[r] + pw_dd[(r + 3) & 3]);
                }
            }
        }
    }
    __builtin_amdgcn_wave_barrier();

    int pw_off = 1 + L.emb_dim;
    for (int blk = 0; blk < L.n_c4_blocks; ++blk) {
        if (lane < L.main_pw) {
            int b_off = blk * 4 * L.main_pw;
            float sum = s_c4[wid][b_off + 0 * L.main_pw + lane]
                      + s_c4[wid][b_off + 1 * L.main_pw + lane]
                      + s_c4[wid][b_off + 2 * L.main_pw + lane]
                      + s_c4[wid][b_off + 3 * L.main_pw + lane];
            dst[pw_off + blk * L.main_pw + lane] = sum;
        }
    }
    int loc_off = pw_off + L.n_c4_blocks * L.main_pw;
    if constexpr (L.local_in > 0) {
        for (int s = lane; s < L.local_in; s += 32) {
            float sum = s_loc[wid][0 * L.local_in + s]
                      + s_loc[wid][1 * L.local_in + s]
                      + s_loc[wid][2 * L.local_in + s]
                      + s_loc[wid][3 * L.local_in + s];
            dst[loc_off + s] = sum;
        }
    }
    int glob_off = loc_off + L.local_in;
    if (lane < MAX_GLOB) dst[glob_off + lane] = s_glob[wid][lane];
}

__global__ void plan_ab_apply_bias_deltas_kernel(float* bias_w, const float* deltas) {
    int p = threadIdx.x;
    if (p < PHASE_COUNT) bias_w[p] -= deltas[p];
}

extern "C" {

int plan_ab_head_len(int arch_id) {
    return make_layout(arch_id).head_len;
}
int plan_ab_emb_dim(int arch_id) {
    return make_layout(arch_id).emb_dim;
}
int plan_ab_ord_stride(int arch_id) {
    HeadLayout L = make_layout(arch_id);
    return 1 + L.emb_dim + L.n_c4_blocks * L.main_pw + L.local_in + MAX_GLOB;
}

int plan_ab_verify_features(
    int n,
    int n_glob,
    int n_features,
    const uint64_t* h_players,
    const uint64_t* h_opps,
    uint32_t* h_out_pats,
    uint32_t* h_out_mob,
    float* h_out_globs
) {
    uint64_t *d_p = nullptr, *d_o = nullptr;
    uint32_t *d_pats = nullptr, *d_mob = nullptr;
    float *d_globs = nullptr;
    HIP_CHECK(hipMalloc(&d_p, (size_t)n * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_o, (size_t)n * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_pats, (size_t)n * n_features * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_mob, (size_t)n * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_globs, (size_t)n * n_glob * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_p, h_players, (size_t)n * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_o, h_opps, (size_t)n * sizeof(uint64_t), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(
        plan_ab_verify_features_kernel,
        dim3((n + 255) / 256), dim3(256), 0, 0,
        n, n_glob, d_p, d_o, d_pats, d_mob, d_globs
    );
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_out_pats, d_pats, (size_t)n * n_features * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_out_mob, d_mob, (size_t)n * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_out_globs, d_globs, (size_t)n * n_glob * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_p)); HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_pats)); HIP_CHECK(hipFree(d_mob)); HIP_CHECK(hipFree(d_globs));
    return 0;
}

int plan_ab_upload_tables(
    int n_patterns,
    int n_features,
    const uint8_t* pat_nsq,
    const uint8_t* pat_coords,
    const uint32_t* pat_offsets,
    const uint8_t* pat_slot,
    const uint8_t* pat_grp4,
    const uint8_t* edge_stab
) {
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_n_patterns), &n_patterns, sizeof(int)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_n_features), &n_features, sizeof(int)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_nsq), pat_nsq, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_coords), pat_coords, n_patterns * DIRS * MAX_PAT_SQ));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_offsets), pat_offsets, n_patterns * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_slot), pat_slot, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_pat_grp4), pat_grp4, n_patterns));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_edge_stab), edge_stab, 65536));
    return 0;
}

PlanABState* plan_ab_create(
    int arch_id,
    uint32_t weight_count,
    uint32_t block_cap,
    uint32_t batch_size,
    float emb_decay,
    float dense_decay,
    float lin_l2,
    float huber_delta,
    const uint32_t* h_mirror_idx,
    const uint8_t* h_is_mir_flag,
    const float* h_init_emb,
    const float* h_init_heads,
    const float* h_init_bias
) {
    PlanABState* s = new PlanABState();
    memset(s, 0, sizeof(PlanABState));
    s->arch_id = arch_id;
    s->L = make_layout(arch_id);
    s->weight_count = weight_count;
    s->block_cap = block_cap;
    s->batch_size = batch_size;
    s->emb_decay = emb_decay;
    s->dense_decay = dense_decay;
    s->lin_l2 = lin_l2;
    s->huber_delta = huber_delta;

    size_t emb_states = (size_t)BUCKETS * weight_count;
    size_t emb_floats = emb_states * s->L.emb_dim;
    size_t lin_slots = (size_t)PHASE_COUNT * weight_count;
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

    if (s->L.use_lin) {
        ok &= alloc_zero((void**)&s->d_lin_w, lin_slots * sizeof(float));
        ok &= alloc_zero((void**)&s->d_lin_sq, lin_slots * sizeof(float));
        ok &= alloc_zero((void**)&s->d_lin_seen, lin_slots * sizeof(uint32_t));
        ok &= alloc_zero((void**)&s->d_lin_grad, lin_slots * sizeof(float));
        ok &= alloc_zero((void**)&s->d_lin_g2, lin_slots * sizeof(float));
        ok &= alloc_zero((void**)&s->d_lin_hits, lin_slots * sizeof(uint32_t));
        ok &= alloc_zero((void**)&s->d_lin_touched, MAX_TOUCHED * sizeof(uint32_t));
    }
    ok &= alloc_zero((void**)&s->d_lin_touched_cnt, sizeof(uint32_t));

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
        ok &= alloc_zero((void**)&s->d_bucket_emb_lr[slot], BUCKETS * sizeof(float));
        ok &= alloc_zero((void**)&s->d_phase_lin_lr[slot], PHASE_COUNT * sizeof(float));
        ok &= (hipEventCreateWithFlags(&s->slot_done[slot], hipEventDisableTiming) == hipSuccess);
        ok &= (hipEventRecord(s->slot_done[slot], s->stream) == hipSuccess);
    }
    ok &= alloc_zero((void**)&s->d_metrics, 3 * sizeof(double));
    ok &= alloc_zero((void**)&s->d_phase_out_sum, PHASE_COUNT * sizeof(double));
    ok &= alloc_zero((void**)&s->d_phase_out_cnt, PHASE_COUNT * sizeof(uint64_t));

    if (!ok) { fprintf(stderr, "plan_ab_create: allocation failed\n"); return nullptr; }

    (void)hipMemcpy(s->d_mirror_idx, h_mirror_idx, (size_t)weight_count * sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_is_mir_flag, h_is_mir_flag, (size_t)weight_count * sizeof(uint8_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_emb, h_init_emb, emb_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_heads, h_init_heads, head_floats * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(s->d_bias_w, h_init_bias, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice);
    (void)hipDeviceSynchronize();
    return s;
}

int plan_ab_reset_epoch_stats(PlanABState* s) {
    HIP_CHECK(hipMemsetAsync(s->d_metrics, 0, 3 * sizeof(double), s->stream));
    HIP_CHECK(hipMemsetAsync(s->d_phase_out_sum, 0, PHASE_COUNT * sizeof(double), s->stream));
    HIP_CHECK(hipMemsetAsync(s->d_phase_out_cnt, 0, PHASE_COUNT * sizeof(uint64_t), s->stream));
    return 0;
}

#define LAUNCH_FWD_BWD(ID) \
    hipLaunchKernelGGL((plan_ab_fwd_bwd_kernel<ID>), \
        dim3(num_groups * wgs_per_group), dim3(B_WG * 32), 0, s->stream, \
        num_groups, (int)start, wgs_per_group, s->weight_count, s->huber_delta, \
        s->d_groups[slot], s->d_records[slot], s->d_mirror_idx, s->d_is_mir_flag, \
        s->d_emb, s->d_heads, s->d_lin_w, s->d_mob_w, s->d_bias_w, \
        s->d_head_grad, s->d_group_stats, \
        s->d_emb_grad, s->d_emb_hits, s->d_emb_seen, s->d_emb_touched, s->d_emb_touched_cnt, \
        s->d_lin_grad, s->d_lin_g2, s->d_lin_hits, s->d_lin_touched, s->d_lin_touched_cnt, \
        s->d_mob_grad, s->d_mob_g2, s->d_mob_hits, \
        s->d_bias_grad, s->d_bias_g2, s->d_bias_hits)

int plan_ab_train_superblock(
    PlanABState* s,
    int num_groups,
    const GroupMeta* h_groups,
    const RawRecord* h_records,
    uint32_t total_records,
    const float* h_bucket_emb_lr,
    const float* h_phase_lin_lr
) {
    if (num_groups <= 0 || num_groups > MAX_GROUPS) return -1;
    uint32_t max_count = 0;
    for (int g = 0; g < num_groups; ++g) if (h_groups[g].count > max_count) max_count = h_groups[g].count;

    int slot = s->cur_slot;
    s->cur_slot ^= 1;
    HIP_CHECK(hipEventSynchronize(s->slot_done[slot]));

    HIP_CHECK(hipMemcpyAsync(s->d_groups[slot], h_groups, (size_t)num_groups * sizeof(GroupMeta), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_records[slot], h_records, (size_t)total_records * sizeof(RawRecord), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_bucket_emb_lr[slot], h_bucket_emb_lr, BUCKETS * sizeof(float), hipMemcpyHostToDevice, s->stream));
    HIP_CHECK(hipMemcpyAsync(s->d_phase_lin_lr[slot], h_phase_lin_lr, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice, s->stream));

    int chunk = (int)s->batch_size;
    int wgs_per_group = (chunk + B_WG - 1) / B_WG;

    for (uint32_t start = 0; start < max_count; start += (uint32_t)chunk) {
        switch (s->arch_id) {
            case 0: LAUNCH_FWD_BWD(0); break;
            case 1: LAUNCH_FWD_BWD(1); break;
            case 2: LAUNCH_FWD_BWD(2); break;
            case 3: LAUNCH_FWD_BWD(3); break;
            case 4: LAUNCH_FWD_BWD(4); break;
            case 5: LAUNCH_FWD_BWD(5); break;
            case 6: LAUNCH_FWD_BWD(6); break;
            default: return -2;
        }
        hipLaunchKernelGGL(
            plan_ab_update_emb_adamw_kernel,
            dim3(1024), dim3(64), 0, s->stream,
            s->weight_count, s->L.emb_dim, s->emb_decay, s->d_bucket_emb_lr[slot],
            s->d_emb_touched, s->d_emb_touched_cnt,
            s->d_emb, s->d_emb_m, s->d_emb_v, s->d_emb_step,
            s->d_emb_grad, s->d_emb_hits
        );
        if (s->L.use_lin) {
            hipLaunchKernelGGL(
                plan_ab_update_lin_adagrad_kernel,
                dim3(512), dim3(64), 0, s->stream,
                s->weight_count, s->lin_l2, s->d_phase_lin_lr[slot],
                s->d_lin_touched, s->d_lin_touched_cnt,
                s->d_lin_w, s->d_lin_sq, s->d_lin_seen,
                s->d_lin_grad, s->d_lin_g2, s->d_lin_hits
            );
        }
        hipLaunchKernelGGL(
            plan_ab_update_heads_kernel,
            dim3(num_groups), dim3(256), 0, s->stream,
            s->arch_id, num_groups, (int)start, chunk, s->dense_decay, s->lin_l2,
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

int plan_ab_get_metrics(PlanABState* s, double* h_metrics) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_metrics, s->d_metrics, 3 * sizeof(double), hipMemcpyDeviceToHost));
    return 0;
}

#define LAUNCH_EVAL(ID) \
    hipLaunchKernelGGL((plan_ab_eval_kernel<ID>), \
        dim3((n + B_WG - 1) / B_WG), dim3(B_WG * 32), 0, s->stream, \
        n, phase, s->weight_count, quant_q8, \
        d_rec, s->d_mirror_idx, s->d_is_mir_flag, \
        s->d_emb, s->d_heads, s->d_lin_w, s->d_mob_w, s->d_bias_w, d_out)

int plan_ab_eval_batch(
    PlanABState* s,
    uint32_t phase,
    int n,
    int quant_q8,
    const RawRecord* h_records,
    float* h_out_preds
) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    RawRecord* d_rec = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_rec, (size_t)n * sizeof(RawRecord)));
    HIP_CHECK(hipMalloc(&d_out, (size_t)n * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_rec, h_records, (size_t)n * sizeof(RawRecord), hipMemcpyHostToDevice));
    switch (s->arch_id) {
        case 0: LAUNCH_EVAL(0); break;
        case 1: LAUNCH_EVAL(1); break;
        case 2: LAUNCH_EVAL(2); break;
        case 3: LAUNCH_EVAL(3); break;
        case 4: LAUNCH_EVAL(4); break;
        case 5: LAUNCH_EVAL(5); break;
        case 6: LAUNCH_EVAL(6); break;
        default: return -2;
    }
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_out_preds, d_out, (size_t)n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_rec));
    HIP_CHECK(hipFree(d_out));
    return 0;
}

#define LAUNCH_ORD(ID) \
    hipLaunchKernelGGL((plan_ab_extract_ord_kernel<ID>), \
        dim3((n + B_WG - 1) / B_WG), dim3(B_WG * 32), 0, s->stream, \
        n, phase, s->weight_count, ord_stride, \
        d_rec, s->d_mirror_idx, s->d_is_mir_flag, \
        s->d_emb, s->d_heads, s->d_lin_w, s->d_mob_w, s->d_bias_w, d_out)

int plan_ab_extract_ord_features(
    PlanABState* s,
    uint32_t phase,
    int n,
    const RawRecord* h_records,
    float* h_out_feats
) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    int ord_stride = plan_ab_ord_stride(s->arch_id);
    RawRecord* d_rec = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_rec, (size_t)n * sizeof(RawRecord)));
    HIP_CHECK(hipMalloc(&d_out, (size_t)n * ord_stride * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_rec, h_records, (size_t)n * sizeof(RawRecord), hipMemcpyHostToDevice));
    switch (s->arch_id) {
        case 0: LAUNCH_ORD(0); break;
        case 1: LAUNCH_ORD(1); break;
        case 2: LAUNCH_ORD(2); break;
        case 3: LAUNCH_ORD(3); break;
        case 4: LAUNCH_ORD(4); break;
        case 5: LAUNCH_ORD(5); break;
        case 6: LAUNCH_ORD(6); break;
        default: return -2;
    }
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipMemcpy(h_out_feats, d_out, (size_t)n * ord_stride * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_rec));
    HIP_CHECK(hipFree(d_out));
    return 0;
}

int plan_ab_apply_bias_deltas(PlanABState* s, const float* h_deltas) {
    HIP_CHECK(hipStreamSynchronize(s->stream));
    float* d_del = nullptr;
    HIP_CHECK(hipMalloc(&d_del, PHASE_COUNT * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_del, h_deltas, PHASE_COUNT * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(plan_ab_apply_bias_deltas_kernel, dim3(1), dim3(64), 0, s->stream, s->d_bias_w, d_del);
    HIP_CHECK(hipStreamSynchronize(s->stream));
    HIP_CHECK(hipFree(d_del));
    return 0;
}

void plan_ab_destroy(PlanABState* s) {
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
    (void)hipFree(s->d_mirror_idx); (void)hipFree(s->d_is_mir_flag);
    (void)hipFree(s->d_lin_w); (void)hipFree(s->d_lin_sq); (void)hipFree(s->d_lin_seen);
    (void)hipFree(s->d_lin_grad); (void)hipFree(s->d_lin_g2); (void)hipFree(s->d_lin_hits);
    (void)hipFree(s->d_lin_touched); (void)hipFree(s->d_lin_touched_cnt);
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
