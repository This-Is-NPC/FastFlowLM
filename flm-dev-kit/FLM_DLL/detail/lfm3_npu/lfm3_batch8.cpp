// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm3_batch8.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

using namespace lfm3_cpu;

namespace {

using clk = std::chrono::steady_clock;

constexpr int UNIT = lfm3_batch8_ctx::UNIT;         // 4608 B
constexpr int Y_UNIT = lfm3_batch8_ctx::Y_UNIT;     // 256 floats
constexpr size_t Y_BYTES = lfm3_batch8_ctx::Y_BYTES;// 1024 B
constexpr int CH = lfm3_batch8_ctx::CH;             // 16
constexpr int MAX_B = lfm3_batch8_ctx::MAX_BATCH;   // 8

constexpr int OP_SINK = 1, OP_POLL = 5, OP_PROJ8_Q40 = 8, OP_PROJ8_Q41 = 9;
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
const npu_tiles HUB = get_tile(5, 0);
constexpr uint32_t HUB_ARGS = 0x8200, HUB_START_LOCK = 0x1F000 + 16 * 10;
constexpr uint32_t P_POLL_BD = 6, P_SINK_BD = 7, P_TOK_BD = 10, P_CAP_Y_BD = 11;
constexpr uint32_t E_S2MM = 1u << 4, K_END_SINK = 2;
constexpr int CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
constexpr uint32_t SENT = 0xFFFFFFFFu;

// IO BO layout (~4.6 MB total)
constexpr size_t P_CMD      = 0;
constexpr size_t P_SINK_HDR = 1 * UNIT;
constexpr size_t P_CAP_HDR  = 2 * UNIT;
constexpr size_t P_SINK_Y   = 3 * UNIT;
constexpr size_t HDR_X      = 4 * UNIT;            // 4 splits * 9 units * 4608 B = 165,888 B
constexpr size_t SPLIT_STRIDE = 9 * UNIT;          // 1 header unit + up to 8 x-units
constexpr size_t Y_BUF      = 256 * 1024;          // 256 KB aligned; max lm_head y = 4032 * 1024 = 4,128,768 B
constexpr size_t IO_TOTAL   = 5 * 1024 * 1024;     // 5 MiB

inline npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
inline uint32_t pctl(int col, int ch, uint32_t bd, uint32_t flags = 0) {
    return (uint32_t)col | ((uint32_t)ch << 3) | (bd << 5) | flags;
}

inline void flush_lines(const void* p, size_t n) {
    const char* c = reinterpret_cast<const char*>(p);
#ifdef __CLFLUSHOPT__
    for (size_t i = 0; i < n; i += 64) _mm_clflushopt(const_cast<char*>(c + i));
    if (n) _mm_clflushopt(const_cast<char*>(c + n - 1));
#else
    for (size_t i = 0; i < n; i += 64) _mm_clflush(c + i);
    if (n) _mm_clflush(c + n - 1);
#endif
    _mm_mfence();
}

inline void flush_line1(const void* p) {
#ifdef __CLFLUSHOPT__
    _mm_clflushopt(const_cast<void*>(p));
#else
    _mm_clflush(p);
#endif
}

// Fast AVX2 exact 2-limb bfp16ebs8 encoder (8 bf16 -> 9B hi + 9B lo, matches scalar bit-for-bit on normal values).
inline void bfp_enc8_pair_u16(uint8_t* __restrict out_hi, uint8_t* __restrict out_lo, const uint16_t* __restrict v) {
    const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v));
    const __m256i v32 = _mm256_cvtepu16_epi32(v16);
    const __m256i ex = _mm256_and_si256(_mm256_srli_epi32(v32, 7), _mm256_set1_epi32(0xFF));
    // Horizontal max of 8 int32 exponents
    __m128i m4 = _mm_max_epi32(_mm256_castsi256_si128(ex), _mm256_extracti128_si256(ex, 1));
    m4 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0x4E));
    m4 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0xB1));
    const int mx = _mm_cvtsi128_si32(m4);
    if (mx <= 5 || mx >= 255) {
        std::memset(out_hi, 0, 9);
        std::memset(out_lo, 0, 9);
        return;
    }
    out_hi[0] = (uint8_t)mx;
    const __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(v32, 16));
    auto exp2_f32 = [](int e) -> float {
        if (e >= -126 && e <= 127) {
            const uint32_t u = (uint32_t)(e + 127) << 23;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        return std::ldexp(1.0f, e);
    };
    const float inv_s = exp2_f32(133 - mx);
    const float s = exp2_f32(mx - 133);
    const __m256i lim_hi = _mm256_set1_epi32(127);
    const __m256i lim_lo = _mm256_set1_epi32(-128);

    // Hardware RNE round to int8 [-128, 127] (exact match to scalar shift+RNE)
    __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(vf, _mm256_set1_ps(inv_s)));
    qi = _mm256_min_epi32(_mm256_max_epi32(qi, lim_lo), lim_hi);
    // Pack 8 int32 -> 8 int8
    const __m128i qlo4 = _mm256_castsi256_si128(qi);
    const __m128i qhi4 = _mm256_extracti128_si256(qi, 1);
    const __m128i q16 = _mm_packs_epi32(qlo4, qhi4);
    const __m128i q8 = _mm_packs_epi16(q16, q16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out_hi + 1), q8);

    // Residual rem = vf - q * scale
    const __m256 rem = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(qi), _mm256_set1_ps(s), vf);
    const __m256i rex = _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(rem), 23), _mm256_set1_epi32(0xFF));
    __m128i rm4 = _mm_max_epi32(_mm256_castsi256_si128(rex), _mm256_extracti128_si256(rex, 1));
    rm4 = _mm_max_epi32(rm4, _mm_shuffle_epi32(rm4, 0x4E));
    rm4 = _mm_max_epi32(rm4, _mm_shuffle_epi32(rm4, 0xB1));
    const int rmx = _mm_cvtsi128_si32(rm4);
    if (rmx <= 5 || rmx >= 255) {
        std::memset(out_lo, 0, 9);
        return;
    }
    out_lo[0] = (uint8_t)rmx;
    __m256i rqi = _mm256_cvtps_epi32(_mm256_mul_ps(rem, _mm256_set1_ps(exp2_f32(133 - rmx))));
    rqi = _mm256_min_epi32(_mm256_max_epi32(rqi, lim_lo), lim_hi);
    const __m128i rq16 = _mm_packs_epi32(_mm256_castsi256_si128(rqi), _mm256_extracti128_si256(rqi, 1));
    const __m128i rq8 = _mm_packs_epi16(rq16, rq16);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out_lo + 1), rq8);
}

// Fast AVX-512 expf(x) (~1e-6 relative error, bit-identical after bf16 rounding)
inline __m512 fast_exp_ps(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-88.0f));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i n = _mm512_cvtps_epi32(fx);
    __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, pow2n);
}

// Pack B tokens' x[B][K] (bf16, stride ldx) for column-block range [cb0 .. cb0+ncb-1] into `dst` (ncb * UNIT bytes).
// Unused token lanes [B..7] are only cleared when B shrinks from the previous call (zero wasted memset in steady state).
inline void pack_x_2limb(uint8_t* dst, const uint16_t* x, int ldx, int B, int cb0, int ncb, bool clear_unused) {
    #pragma omp parallel for num_threads(host_threads()) schedule(static) if(B >= 4 && ncb >= 4)
    for (int cb = 0; cb < ncb; cb++) {
        uint8_t* xh_base = dst + (size_t)cb * UNIT;
        uint8_t* xl_base = xh_base + 2304;
        const int k_base = (cb0 + cb) * 256;
        for (int kt = 0; kt < 32; kt++) {
            uint8_t* th = xh_base + (size_t)kt * 72;
            uint8_t* tl = xl_base + (size_t)kt * 72;
            const int koff = k_base + kt * 8;
            for (int t = 0; t < B; t++) {
                bfp_enc8_pair_u16(th + t * 9, tl + t * 9, x + (size_t)t * ldx + koff);
            }
            if (clear_unused && B < MAX_B) {
                std::memset(th + B * 9, 0, (size_t)(MAX_B - B) * 9);
                std::memset(tl + B * 9, 0, (size_t)(MAX_B - B) * 9);
            }
        }
    }
}

// Pack one 32x256 Q4_0 block from qmat into batch8 UNIT (4608 B):
//   [0..511]    scales bf16[rt 4][g 8][r 8]
//   [512..4607] qs int4[rt 4][g 8][kk 4][r 8][k 8] (low nibble = even k, high nibble = odd k)
// If `flip_sign` is true (Q4_1 lm_head), nibbles u (0..15) are XORed with 8 -> signed s = u - 8 (-8..+7).
inline void pack_q40_unit(uint8_t* dst, const uint8_t* src_blk, bool flip_sign) {
    const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_blk);        // [g 8][row 32]
    const uint8_t* src_qs = src_blk + 1024;                                     // [plane 2][col 256][8]
    uint16_t* dst_sc = reinterpret_cast<uint16_t*>(dst);
    uint8_t* dst_qs = dst + 512;

    for (int rt = 0; rt < 4; rt++) {
        for (int g = 0; g < 8; g++) {
            std::memcpy(dst_sc + rt * 64 + g * 8, src_sc + g * 32 + rt * 8, 8 * sizeof(uint16_t));
            for (int kk = 0; kk < 4; kk++) {
                uint8_t* out_tile = dst_qs + rt * 1024 + g * 128 + kk * 32;
                const int col0 = g * 32 + kk * 8;
                for (int r = 0; r < 8; r++) {
                    const int row = rt * 8 + r;
                    const int plane = row >> 4;
                    const int sub = row & 15;
                    const int byte_j = sub >> 1;
                    const int nib_shift = (sub & 1) * 4;
                    const uint8_t* pbase = src_qs + (size_t)plane * 256 * 8 + byte_j;
                    for (int k2 = 0; k2 < 4; k2++) {
                        uint8_t n0 = (pbase[(size_t)(col0 + 2 * k2) * 8] >> nib_shift) & 0x0Fu;
                        uint8_t n1 = (pbase[(size_t)(col0 + 2 * k2 + 1) * 8] >> nib_shift) & 0x0Fu;
                        if (flip_sign) { n0 ^= 8u; n1 ^= 8u; }
                        out_tile[r * 4 + k2] = (uint8_t)(n0 | (n1 << 4));
                    }
                }
            }
        }
    }
}

// Pack Q4_1 mins unit for one row-block across ncb=8 col-blocks (4096 B used + 512 B zero pad = 4608 B):
//   mins'[rt 4][cb 8][g 8][r 8] where min' = min + 8 * scale.
inline void pack_q41_mins_unit(uint8_t* dst, const qmat& m, int rb) {
    std::memset(dst, 0, UNIT);
    uint16_t* dst_m = reinterpret_cast<uint16_t*>(dst);
    const int ncb = m.col_blocks();
    for (int cb = 0; cb < ncb; cb++) {
        const uint8_t* blk = m.block(rb, cb);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t* mn = sc + 256;
        for (int rt = 0; rt < 4; rt++) {
            for (int g = 0; g < 8; g++) {
                for (int r = 0; r < 8; r++) {
                    const int idx = g * 32 + rt * 8 + r;
                    dst_m[rt * 512 + cb * 64 + g * 8 + r] = f2bf(bf2f(mn[idx]) + 8.0f * bf2f(sc[idx]));
                }
            }
        }
    }
}

inline uint64_t add_addr48(uint64_t base, size_t off) {
    const uint64_t flags = base & 0xFFFF000000000000ull;
    const uint64_t lo48 = (base & 0x0000FFFFFFFFFFFFull) + (uint64_t)off;
    return flags | (lo48 & 0x0000FFFFFFFFFFFFull);
}

// Fast quantize DH=128 bf16 vector to symmetric int8 + fp32 scale
inline void quant_head_i8(int8_t* dst_q, float& dst_scale, const uint16_t* src, int DH) {
    __m512 amax = _mm512_setzero_ps();
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int d = 0; d < DH; d += 16)
        amax = _mm512_max_ps(amax, _mm512_and_ps(bf16_to_f32_16(src + d), abs_mask));
    const float mx = _mm512_reduce_max_ps(amax);
    uint32_t mxb = 0;
    std::memcpy(&mxb, &mx, sizeof(mxb));
    // Guard zero, tiny subnormals (where 127/mx overflows to +Inf), and Inf/NaN.
    if (mxb < 0x05000000u || (mxb & 0x7F800000u) == 0x7F800000u) {
        dst_scale = 0.0f;
        std::memset(dst_q, 0, DH);
        return;
    }
    dst_scale = mx / 127.0f;
    const __m512 inv = _mm512_set1_ps(127.0f / mx);
    const __m512 lo = _mm512_set1_ps(-127.0f), hi = _mm512_set1_ps(127.0f);
    for (int d = 0; d < DH; d += 16) {
        __m512 qf = _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(bf16_to_f32_16(src + d), inv), _MM_FROUND_TO_NEAREST_INT), lo), hi);
        __m128i q8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qf));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + d), q8);
    }
}

} // namespace

struct lfm3_batch8_ctx::NpuState {
    struct pentry { uint32_t ctl, words; uint64_t addr; };
    struct pphase { std::vector<pentry> e; std::vector<size_t> sent; };

    struct proj_desc {
        int bo_idx = 0;       // 0 = w_body0, 1 = w_body1, 2 = w_lm
        size_t base_off = 0;  // byte offset inside BO
        int splits = 1;       // 1 for normal, 4 for down_proj
        int ng = 0;           // row-blocks (32 rows each) per channel
        int ncb[4] = {0, 0, 0, 0};
        int cb0[4] = {0, 0, 0, 0};
        size_t ch_bytes[4] = {0, 0, 0, 0};
        size_t ch_off[CH] = {};
        bool is_q41 = false;
    };

    struct layer_projs {
        proj_desc p0;      // conv: in_proj [6144x2048], attn: qkv [3072x2048]
        proj_desc p1;      // conv: out_proj [2048x2048], attn: o_proj [2048x2048]
        proj_desc upgate;  // [15360x2048] (up [0..7679] | gate [7680..15359])
        proj_desc down;    // [2048x7680] (4 K-splits across 16 channels)
    };

    npu_app_manager* mgr = nullptr;
    npu_app a_cap, a_pst;
    buffer<u8> io, w_body0, w_body1, w_lm;
    uint64_t d_io = 0, d_bo[3] = {0, 0, 0};

    flm_rt::run pst_run;
    bool pst_on = false;
    bool pst_wedged = false;
    clk::time_point pst_t0;
    uint32_t pst_seq = 0;
    int idle_polls = 250000;
    int last_packed_B[4] = {0, 0, 0, 0};

    std::vector<layer_projs> lproj;
    proj_desc lm_proj;
    pphase scratch_phase;

    // Host scratch for up to MAX_B tokens (zero per-token heap allocs!)
    std::vector<uint16_t> x_res;     // [MAX_B][D]
    std::vector<uint16_t> h_norm;    // [MAX_B][D]
    std::vector<uint16_t> bcx_qkv;   // [MAX_B][3*D]
    std::vector<uint16_t> mix_out;   // [MAX_B][D]
    std::vector<uint16_t> up_gate;   // [MAX_B][2*I]
    std::vector<uint16_t> hid;       // [MAX_B][I]
    std::vector<uint16_t> o_tmp;     // [MAX_B][D]
    std::vector<float> gates_f;      // [MAX_B][num_heads]
    std::vector<float> rope_cos_k[2]; // [MAX_B][DH/2] for full (0) and swa (1)
    std::vector<float> rope_sin_k[2]; // [MAX_B][DH/2]
    std::vector<std::vector<float>> attn_scores_pool; // [MAX_B * nkv] pre-allocated score buffers

    // Profile stats
    long prof_steps = 0, prof_tokens = 0, prof_restarts = 0;
    double prof_npu_body_ms = 0, prof_npu_lm_ms = 0, prof_pack_ms = 0, prof_conv_ms = 0, prof_attn_ms = 0, prof_glue_ms = 0;

    uint32_t* cmd_ptr() { return reinterpret_cast<uint32_t*>(io.data() + P_CMD); }

    bool sink_in() const {
        const uint8_t* p = io.data() + P_SINK_Y + Y_BYTES - sizeof(uint32_t);
        _mm_clflush(p);
        _mm_mfence();
        return *reinterpret_cast<const volatile uint32_t*>(p) != SENT;
    }

    void build_cap_app() {
        a_cap = mgr->create_app();
        npu_sequence* seq = a_cap.seq();
        seq->clear_cmds();
        for (int k = 0; k < 4; k++) {
            seq->npu_dma_memcpy_nd(1, k, MM2S, IT[0], npu_bd_id(12 + k), chn(k & 1),
                                   {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                                   -1, 0, false, normal_cache, 15, false);
        }
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 3);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_CAP_Y_BD), it_channel_1,
                               {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(2), it_channel_1,
                               {0, 0, 0, (uint32_t)P_CAP_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        seq->cmds2seq();
        a_cap.update_ctrl_seq();
    }

    void build_pst_app() {
        a_pst = mgr->create_app();
        npu_sequence* seq = a_pst.seq();
        seq->clear_cmds();
        for (int col = 0; col < 8; col++) {
            for (int bd : {0, 1, 2, 3, 4, 5}) {
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd >= 2 && bd < 4 ? 1 : (bd >= 4 ? (bd & 1) : 0)),
                                       {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                                       -1, 0, false, normal_cache, 15, false);
            }
            for (int r = 0; r < 2; r++) {
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r),
                                       {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1},
                                       -1, 0, false, normal_cache, 15, false);
            }
        }
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_POLL_BD), it_channel_1,
                               {0, 0, 0, (uint32_t)P_CMD}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                               -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(P_SINK_BD), it_channel_0,
                               {0, 0, 0, (uint32_t)P_SINK_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1},
                               -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(P_TOK_BD), it_channel_0,
                               {0, 0, 0, (uint32_t)(P_SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1},
                               -1, 0, false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 6, (uint32_t)idle_polls);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 4);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_wait(IT[0], S2MM, it_channel_0);
        seq->cmds2seq();
        a_pst.update_ctrl_seq();
    }

    void capture_addrs(buffer<u8>& b1, buffer<u8>& b2, buffer<u8>& b3, uint64_t out[4]) {
        std::memset(io.data() + P_CAP_HDR, 0, UNIT);
        int32_t* h = reinterpret_cast<int32_t*>(io.data() + P_CAP_HDR);
        h[0] = OP_POLL;
        h[1] = 1; // want_reply
        std::memset(io.data() + P_SINK_Y, 0, Y_BYTES);
        io.sync_to_device();
        flm_rt::run run = a_cap.create_run(io, b1, b2, b3);
        run.start();
        flm::npu::wait_for_completion(run, "lfm3 batch8 capture");
        io.sync_from_device();
        const uint32_t* w = reinterpret_cast<const uint32_t*>(io.data() + P_SINK_Y);
        for (int k = 0; k < 4; k++) out[k] = ((uint64_t)w[2 * k + 1] << 32) | (uint64_t)w[2 * k];
    }

    void pst_start() {
        std::memset(io.data() + P_CMD, 0, UNIT);
        reinterpret_cast<int32_t*>(io.data() + P_CMD)[0] = OP_POLL;
        reinterpret_cast<int32_t*>(io.data() + P_CMD)[1] = 0;
        std::memset(io.data() + P_SINK_HDR, 0, UNIT);
        reinterpret_cast<int32_t*>(io.data() + P_SINK_HDR)[0] = OP_SINK;
        *reinterpret_cast<uint32_t*>(io.data() + P_SINK_Y) = SENT;
        *reinterpret_cast<uint32_t*>(io.data() + P_SINK_Y + Y_BYTES - sizeof(uint32_t)) = SENT;
        flush_lines(io.data() + P_CMD, 4 * UNIT);
        pst_seq = 0;
        pst_t0 = clk::now();
        pst_run = a_pst.create_run(io);
        pst_run.start();
        pst_on = true;
    }

    void pst_issue(const pphase& p, uint32_t kind = 0) {
        u8* b = io.data();
        for (size_t off : p.sent) {
            *reinterpret_cast<uint32_t*>(b + off) = SENT;
            flush_line1(b + off);
        }
        uint32_t* e = cmd_ptr() + CMD_E;
        const uint32_t hi_flags = (uint32_t)(d_io >> 32) & 0xFFFF0000u;
        for (size_t i = 0; i < p.e.size(); i++) {
            const uint64_t a = p.e[i].addr;
            e[4 * i + 0] = p.e[i].ctl;
            e[4 * i + 1] = p.e[i].words;
            e[4 * i + 2] = (uint32_t)a;
            e[4 * i + 3] = hi_flags | ((uint32_t)(a >> 32) & 0xFFFFu);
        }
        cmd_ptr()[CMD_N] = (uint32_t)p.e.size();
        cmd_ptr()[CMD_KIND] = kind;
        flush_lines(b + P_CMD, 4 * (CMD_E + 4 * p.e.size()));
        ++pst_seq;
        cmd_ptr()[CMD_SEQ] = pst_seq;
        cmd_ptr()[CMD_SEQ_END] = pst_seq;
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ);
        _mm_clflush(b + P_CMD + 4 * CMD_SEQ_END);
        _mm_mfence();
    }

    int pst_wait(const pphase& p, int timeout_ms) {
        u8* b = io.data();
        const auto end = clk::now() + std::chrono::milliseconds(timeout_ms);
        const size_t ns = p.sent.size();
        uint64_t pend = ns >= 64 ? ~0ull : ((1ull << ns) - 1ull);
        for (int n = 0; pend; n++) {
            for (uint64_t m = pend; m; m &= m - 1) flush_line1(b + p.sent[std::countr_zero(m)]);
            _mm_mfence();
            for (uint64_t m = pend; m; m &= m - 1) {
                const int i = std::countr_zero(m);
                if (*reinterpret_cast<const volatile uint32_t*>(b + p.sent[i]) != SENT) pend &= ~(1ull << i);
            }
            if (pend && (n & 63) == 63) {
                if (sink_in()) return 1;
                if (clk::now() > end) return 2;
            }
        }
        return 0;
    }

    void pst_reap() {
        if (!pst_on) return;
        flm::npu::wait_for_completion(pst_run, "lfm3 batch8 persist");
        pst_on = false;
    }

    void pst_end(int timeout_ms = 2000) {
        if (!pst_on) return;
        pphase empty;
        pst_issue(empty, K_END_SINK);
        const auto end = clk::now() + std::chrono::milliseconds(timeout_ms);
        while (!sink_in()) {
            if (clk::now() > end) {
                pst_wedged = true;
                pst_on = false;
                throw std::runtime_error("lfm3 batch8: persistent hub stop timed out");
            }
        }
        pst_reap();
    }

    void exec_proj(const proj_desc& pd, const uint16_t* x_in, int ldx, int B, const uint16_t* xs_hi_lo = nullptr) {
        if (pst_wedged) throw std::runtime_error("lfm3 batch8: persistent overlay is wedged after timeout");
        // Refresh persistent NPU run mid-step if needed so long-context B=8 steps never hit amdxdna's ~2s watchdog.
        if (pst_on && std::chrono::duration<double, std::milli>(clk::now() - pst_t0).count() >= 1200.0) {
            pst_end();
        }
        const auto tp0 = clk::now();
        // Build headers + x-units for each split in io[HDR_X + s * SPLIT_STRIDE]
        for (int s = 0; s < pd.splits; s++) {
            const bool clear_unused = (B < last_packed_B[s]);
            uint8_t* sp = io.data() + HDR_X + (size_t)s * SPLIT_STRIDE;
            int32_t* h = reinterpret_cast<int32_t*>(sp);
            h[0] = pd.is_q41 ? OP_PROJ8_Q41 : OP_PROJ8_Q40;
            h[1] = pd.ng;
            h[2] = pd.ncb[s];
            h[3] = 0;
            if (pd.is_q41 && xs_hi_lo) {
                std::memcpy(sp + 128, xs_hi_lo, 2048);
                flush_lines(sp, 2176);
            } else {
                flush_line1(sp);
            }
            pack_x_2limb(sp + UNIT, x_in, ldx, B, pd.cb0[s], pd.ncb[s], clear_unused);
            flush_lines(sp + UNIT, (size_t)pd.ncb[s] * UNIT);
            last_packed_B[s] = B;
        }
        const auto tp1 = clk::now();
        prof_pack_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        pphase& ph = scratch_phase;
        ph.e.clear();
        ph.sent.clear();
        const int cps = CH / pd.splits;
        const uint64_t wa_base = d_bo[pd.bo_idx];
        for (int c = 0; c < CH; c++) {
            const int col = c & 7, rr = c >> 3, s = c / cps;
            const uint32_t hx_words = (uint32_t)((1 + pd.ncb[s]) * (UNIT / 4));
            ph.e.push_back({pctl(col, rr, 2 * rr), hx_words, add_addr48(d_io, HDR_X + (size_t)s * SPLIT_STRIDE)});
            ph.e.push_back({pctl(col, rr, 2 * rr + 1), (uint32_t)(pd.ch_bytes[s] / 4), add_addr48(wa_base, pd.base_off + pd.ch_off[c])});
            ph.sent.push_back(Y_BUF + ((size_t)c * pd.ng + pd.ng - 1) * Y_BYTES + (Y_UNIT - 1) * sizeof(float));
        }
        for (int c = 0; c < CH; c++) {
            const int col = c & 7, rr = c >> 3;
            ph.e.push_back({pctl(col, rr, 8 + rr, E_S2MM), (uint32_t)(pd.ng * Y_UNIT), add_addr48(d_io, Y_BUF + (size_t)c * pd.ng * Y_BYTES)});
        }

        const auto tn0 = clk::now();
        for (int attempt = 0;; attempt++) {
            if (!pst_on) pst_start();
            pst_issue(ph);
            const int r = pst_wait(ph, 3000);
            if (r == 0) break;
            if (r == 1 && attempt == 0) {
                pst_reap();
                prof_restarts++;
                continue;
            }
            u8* b = io.data();
            uint64_t pend_dbg = 0;
            for (size_t i = 0; i < ph.sent.size(); i++) {
                _mm_clflush(b + ph.sent[i]);
                _mm_mfence();
                if (*reinterpret_cast<const volatile uint32_t*>(b + ph.sent[i]) == SENT) pend_dbg |= (1ull << i);
            }
            std::fprintf(stderr, "batch8 timeout diag: r=%d bo=%d off=%zu splits=%d ng=%d q41=%d B=%d seq=%u pend=0x%llx sink=%d\n",
                         r, pd.bo_idx, pd.base_off, pd.splits, pd.ng, (int)pd.is_q41, B, pst_seq,
                         (unsigned long long)pend_dbg, (int)sink_in());
            if (r == 1) {
                pst_reap();
            } else {
                try { pst_end(300); } catch (...) { pst_wedged = true; pst_on = false; }
            }
            throw std::runtime_error("lfm3 batch8: persistent phase timed out (" + std::to_string(r) + ")");
        }
        // Invalidate CPU cache lines for the output y region so host reads fresh NPU results
        const size_t y_tot = (size_t)CH * pd.ng * Y_BYTES;
        flush_lines(io.data() + Y_BUF, y_tot);
        const double dms = std::chrono::duration<double, std::milli>(clk::now() - tn0).count();
        if (pd.is_q41) prof_npu_lm_ms += dms;
        else prof_npu_body_ms += dms;
    }
};

// Unpack standard 1-split y_buf ([ch 16][g ng][rt 4][tok 8][r 8] fp32) -> dst[B][Dout] bf16.
static inline void unpack_y_bf16(uint16_t* dst, int ldd, const float* y_buf, int ng, int B, int total_rows) {
    const int total_rb = CH * ng;
    #pragma omp parallel for num_threads(host_threads()) schedule(static) if(total_rb >= 512 && B >= 2)
    for (int rb = 0; rb < total_rb; rb++) {
        const float* yb = y_buf + (size_t)rb * Y_UNIT;
        const int row0 = rb * 32;
        if (row0 >= total_rows) continue;
        const int rlim = std::min(32, total_rows - row0);
        for (int t = 0; t < B; t++) {
            uint16_t* out = dst + (size_t)t * ldd + row0;
            if (rlim == 32) {
                __m512 v01 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(yb + 0 * 64 + t * 8)),
                                                _mm256_loadu_ps(yb + 1 * 64 + t * 8), 1);
                __m512 v23 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(yb + 2 * 64 + t * 8)),
                                                _mm256_loadu_ps(yb + 3 * 64 + t * 8), 1);
                f32_to_bf16_16(out, v01);
                f32_to_bf16_16(out + 16, v23);
            } else {
                for (int i = 0; i < rlim; i++) out[i] = f2bf(yb[(i >> 3) * 64 + t * 8 + (i & 7)]);
            }
        }
    }
}

// Unpack 4-split down_proj y_buf (4 splits x 4 ch x 16 rb = 64 rb = D=2048) and sum the 4 fp32 partials -> dst[B][D] bf16.
static inline void unpack_down4_bf16(uint16_t* dst, int ldd, const float* y_buf, int ng, int B) {
    const int ch_per_split = CH / 4; // 4
    const size_t split_floats = (size_t)ch_per_split * ng * Y_UNIT;
    const int total_rb = ch_per_split * ng; // 64
    for (int rb = 0; rb < total_rb; rb++) {
        const float* y0 = y_buf + (size_t)rb * Y_UNIT;
        const float* y1 = y0 + split_floats;
        const float* y2 = y1 + split_floats;
        const float* y3 = y2 + split_floats;
        const int row0 = rb * 32;
        for (int t = 0; t < B; t++) {
            uint16_t* out = dst + (size_t)t * ldd + row0;
            auto sum8 = [&](int rt) -> __m256 {
                const int off = rt * 64 + t * 8;
                return _mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(y0 + off), _mm256_loadu_ps(y1 + off)),
                    _mm256_add_ps(_mm256_loadu_ps(y2 + off), _mm256_loadu_ps(y3 + off)));
            };
            f32_to_bf16_16(out, _mm512_insertf32x8(_mm512_castps256_ps512(sum8(0)), sum8(1), 1));
            f32_to_bf16_16(out + 16, _mm512_insertf32x8(_mm512_castps256_ps512(sum8(2)), sum8(3), 1));
        }
    }
}

bool lfm3_batch8_ctx::is_supported(const lfm3_desc& d) {
    if (d.DH != 128 || d.num_kv_heads == 0 || d.num_heads != 4 * d.num_kv_heads) return false;
    if (d.DQ != d.num_heads * d.DH || d.DK != d.num_kv_heads * d.DH || d.DV != d.DK) return false;
    if (d.D < 512 || d.D > 2048 || (d.D % 512) != 0) return false;
    const uint32_t I = d.intermediate_size;
    if (I < 25 * 256 || I > 32 * 256 || (I % 512) != 0) return false;
    if (d.conv_kernel < 2 || (d.conv_kernel - 1) > 8) return false;
    if (d.sliding_window == 0 || d.sliding_window > 4096) return false;
    const size_t lm_ng = ((size_t)d.vocab_size + (CH * 32 - 1)) / (CH * 32);
    if (Y_BUF + (size_t)CH * lm_ng * Y_BYTES > IO_TOTAL) return false;
    return true;
}

lfm3_batch8_ctx::lfm3_batch8_ctx(npu_xclbin_manager* npu, const std::string& xclbin_path,
                                 const lfm3_desc& d, uint32_t max_len, bool use_int8_kv)
    : desc(&d), MAX_L(max_len), kv_int8(use_int8_kv), ns(std::make_unique<NpuState>()) {
    if (!is_supported(d)) {
        throw std::runtime_error("lfm3 batch8: unsupported model geometry");
    }
    profile = std::getenv("LFM3_PROFILE") != nullptr;
    if (const char* e = std::getenv("LFM3_BATCH8_IDLE")) {
        int v = std::atoi(e);
        if (v > 0) ns->idle_polls = v;
    }

    conv_slot_idx.assign(d.num_hidden_layers, -1);
    swa_slot_idx.assign(d.num_hidden_layers, -1);
    full_slot_idx.assign(d.num_hidden_layers, -1);
    for (uint32_t li = 0; li < d.num_hidden_layers; li++) {
        if (d.kinds[li] == lfm3_block_kind::conv) conv_slot_idx[li] = num_conv++;
        else if (d.kinds[li] == lfm3_block_kind::sliding_attention) swa_slot_idx[li] = num_swa++;
        else full_slot_idx[li] = num_full++;
    }

    ns->mgr = npu->register_xclbin(xclbin_path);
    ns->build_cap_app();
    ns->build_pst_app();
    ns->io = ns->a_pst.create_bo_buffer<u8>(IO_TOTAL);
    std::memset(ns->io.data(), 0, IO_TOTAL);

    const uint32_t D = d.D, I = d.intermediate_size;
    ns->x_res.resize((size_t)MAX_B * D);
    ns->h_norm.resize((size_t)MAX_B * D);
    ns->bcx_qkv.resize((size_t)MAX_B * 3 * D);
    ns->mix_out.resize((size_t)MAX_B * D);
    ns->up_gate.resize((size_t)MAX_B * 2 * I);
    ns->hid.resize((size_t)MAX_B * I);
    ns->o_tmp.resize((size_t)MAX_B * D);
    ns->gates_f.resize((size_t)MAX_B * d.num_heads);
    ns->rope_cos_k[0].resize((size_t)MAX_B * (d.DH / 2));
    ns->rope_sin_k[0].resize((size_t)MAX_B * (d.DH / 2));
    ns->rope_cos_k[1].resize((size_t)MAX_B * (d.DH / 2));
    ns->rope_sin_k[1].resize((size_t)MAX_B * (d.DH / 2));
    ns->attn_scores_pool.resize((size_t)MAX_B * d.num_kv_heads);

    // Allocate slot 0 immediately; slots 1..7 lazily allocated on first reset_slot / fork_slot to save RAM when B=1!
    slots.resize(MAX_B);
    reset_slot(0);
}

lfm3_batch8_ctx::~lfm3_batch8_ctx() {
    if (ns && ns->pst_on) {
        try { ns->pst_end(); } catch (...) {}
    }
    if (ns && profile && ns->prof_steps > 0) {
        const double st = (double)ns->prof_steps;
        std::fprintf(stderr,
            "batch8 profile (%ld steps, %ld tokens, %ld restarts): body_npu %.2f  lm_npu %.2f  pack %.2f  conv %.2f  attn %.2f  glue %.2f ms/step\n",
            ns->prof_steps, ns->prof_tokens, ns->prof_restarts,
            ns->prof_npu_body_ms / st, ns->prof_npu_lm_ms / st, ns->prof_pack_ms / st,
            ns->prof_conv_ms / st, ns->prof_attn_ms / st, ns->prof_glue_ms / st);
    }
}

void lfm3_batch8_ctx::stop_persist() {
    if (ns && ns->pst_on) {
        try {
            ns->pst_end();
        } catch (...) {
            if (ns->pst_wedged) ready = false;
            throw;
        }
    }
}

void lfm3_batch8_ctx::reset_slot(int s) {
    if (s < 0 || s >= MAX_B) throw std::runtime_error("lfm3 batch8: invalid slot");
    slot_state& st = slots[s];
    st.ctx = 0;
    const size_t conv_elems = (size_t)num_conv * (desc->conv_kernel - 1) * desc->D;
    const size_t swa_elems  = (size_t)num_swa * 2 * desc->num_kv_heads * desc->sliding_window * desc->DH;
    const size_t full_elems = (size_t)num_full * 2 * desc->num_kv_heads * MAX_L * desc->DH;
    if (st.conv_ring.size() != conv_elems) st.conv_ring.assign(conv_elems, 0);
    else std::memset(st.conv_ring.data(), 0, conv_elems * sizeof(uint16_t));
    if (st.swa_kv.size() != swa_elems) st.swa_kv.assign(swa_elems, 0);
    else std::memset(st.swa_kv.data(), 0, swa_elems * sizeof(uint16_t));
    if (kv_int8) {
        if (st.full_kv_i8.size() != full_elems) st.full_kv_i8.assign(full_elems, 0);
        else std::memset(st.full_kv_i8.data(), 0, full_elems);
        const size_t sc_elems = (size_t)num_full * 2 * desc->num_kv_heads * MAX_L;
        if (st.full_kv_scale.size() != sc_elems) st.full_kv_scale.assign(sc_elems, 0.0f);
        else std::memset(st.full_kv_scale.data(), 0, sc_elems * sizeof(float));
    } else {
        if (st.full_kv_bf16.size() != full_elems) st.full_kv_bf16.assign(full_elems, 0);
        else std::memset(st.full_kv_bf16.data(), 0, full_elems * sizeof(uint16_t));
    }
}

void lfm3_batch8_ctx::fork_slot(int src, int dst) {
    if (src < 0 || src >= MAX_B || dst < 0 || dst >= MAX_B || src == dst) return;
    reset_slot(dst);
    const slot_state& a = slots[src];
    if (a.conv_ring.empty()) return;
    slot_state& b = slots[dst];
    b.ctx = a.ctx;
    std::memcpy(b.conv_ring.data(), a.conv_ring.data(), a.conv_ring.size() * sizeof(uint16_t));
    std::memcpy(b.swa_kv.data(), a.swa_kv.data(), a.swa_kv.size() * sizeof(uint16_t));
    if (a.ctx > 0) {
        const uint32_t nkv = desc->num_kv_heads, DH = desc->DH;
        for (int fi = 0; fi < num_full; fi++) {
            for (int is_v = 0; is_v < 2; is_v++) {
                for (uint32_t kh = 0; kh < nkv; kh++) {
                    const size_t head_base = (((size_t)fi * 2 + is_v) * nkv + kh) * MAX_L;
                    if (kv_int8) {
                        std::memcpy(&b.full_kv_i8[head_base * DH], &a.full_kv_i8[head_base * DH], (size_t)a.ctx * DH);
                        std::memcpy(&b.full_kv_scale[head_base], &a.full_kv_scale[head_base], (size_t)a.ctx * sizeof(float));
                    } else {
                        std::memcpy(&b.full_kv_bf16[head_base * DH], &a.full_kv_bf16[head_base * DH], (size_t)a.ctx * DH * sizeof(uint16_t));
                    }
                }
            }
        }
    }
}

void lfm3_batch8_ctx::update_max_length(uint32_t new_max_l) {
    if (new_max_l <= MAX_L) return;
    const uint32_t old_max_l = MAX_L;
    MAX_L = new_max_l;
    const uint32_t nkv = desc->num_kv_heads, DH = desc->DH;
    for (int s = 0; s < MAX_B; s++) {
        slot_state& st = slots[s];
        if (st.conv_ring.empty()) continue; // unallocated lazy slot
        const uint32_t keep = std::min<uint32_t>((uint32_t)st.ctx, std::min(old_max_l, new_max_l));
        const size_t full_elems = (size_t)num_full * 2 * nkv * new_max_l * DH;
        if (kv_int8) {
            std::vector<int8_t> nq(full_elems, 0);
            std::vector<float> ns_sc((size_t)num_full * 2 * nkv * new_max_l, 0.0f);
            for (int fi = 0; fi < num_full; fi++)
                for (int iv = 0; iv < 2; iv++)
                    for (uint32_t kh = 0; kh < nkv; kh++) {
                        const size_t ob = (((size_t)fi * 2 + iv) * nkv + kh) * old_max_l;
                        const size_t nb = (((size_t)fi * 2 + iv) * nkv + kh) * new_max_l;
                        if (keep) {
                            std::memcpy(&nq[nb * DH], &st.full_kv_i8[ob * DH], (size_t)keep * DH);
                            std::memcpy(&ns_sc[nb], &st.full_kv_scale[ob], (size_t)keep * sizeof(float));
                        }
                    }
            st.full_kv_i8 = std::move(nq);
            st.full_kv_scale = std::move(ns_sc);
        } else {
            std::vector<uint16_t> nb_kv(full_elems, 0);
            for (int fi = 0; fi < num_full; fi++)
                for (int iv = 0; iv < 2; iv++)
                    for (uint32_t kh = 0; kh < nkv; kh++) {
                        const size_t ob = (((size_t)fi * 2 + iv) * nkv + kh) * old_max_l;
                        const size_t nb = (((size_t)fi * 2 + iv) * nkv + kh) * new_max_l;
                        if (keep) std::memcpy(&nb_kv[nb * DH], &st.full_kv_bf16[ob * DH], (size_t)keep * DH * sizeof(uint16_t));
                    }
            st.full_kv_bf16 = std::move(nb_kv);
        }
        st.ctx = (int)keep;
    }
}

void lfm3_batch8_ctx::import_slot(int slot, int ctx_len,
                                  const std::vector<buffer<bf16>>& conv_hist,
                                  const std::vector<int>& conv_index,
                                  const std::vector<buffer<bf16>>& kv_cache,
                                  uint32_t src_max_l) {
    slot_state& st = slots[slot];
    if (st.conv_ring.empty()) reset_slot(slot);
    st.ctx = ctx_len;
    const uint32_t D = desc->D, R = desc->conv_kernel - 1, W = desc->sliding_window;
    const uint32_t nkv = desc->num_kv_heads, DH = desc->DH;

    // Conv history (oldest-first in conv_hist -> ring slot (ctx_len + j) % R)
    for (uint32_t li = 0; li < desc->num_hidden_layers; li++) {
        const int ci = conv_slot_idx[li];
        if (ci < 0) continue;
        const uint16_t* src = u16p(conv_hist[conv_index[li]].data());
        uint16_t* dst = &st.conv_ring[(size_t)ci * R * D];
        for (uint32_t j = 0; j < R; j++) {
            const uint32_t rslot = ((uint32_t)ctx_len + j) % R;
            std::memcpy(dst + (size_t)rslot * D, src + (size_t)j * D, (size_t)D * sizeof(uint16_t));
        }
    }

    // Attention KV caches
    #pragma omp parallel for num_threads(host_threads()) schedule(dynamic) if(ctx_len >= 64)
    for (int li = 0; li < (int)desc->num_hidden_layers; li++) {
        if (!desc->is_attn_layer(li)) continue;
        const uint16_t* kv = u16p(kv_cache[li].data());
        if (swa_slot_idx[li] >= 0) {
            const int si = swa_slot_idx[li];
            const int lo = std::max(0, ctx_len - (int)W);
            for (int iv = 0; iv < 2; iv++) {
                for (uint32_t kh = 0; kh < nkv; kh++) {
                    uint16_t* dst = &st.swa_kv[(((size_t)si * 2 + iv) * nkv + kh) * W * DH];
                    for (int pos = lo; pos < ctx_len; pos++) {
                        std::memcpy(dst + (size_t)(pos % W) * DH,
                                    kv + desc->kv_index(iv != 0, kh, pos, 0, src_max_l),
                                    (size_t)DH * sizeof(uint16_t));
                    }
                }
            }
        } else {
            const int fi = full_slot_idx[li];
            for (int iv = 0; iv < 2; iv++) {
                for (uint32_t kh = 0; kh < nkv; kh++) {
                    const size_t hbase = (((size_t)fi * 2 + iv) * nkv + kh) * MAX_L;
                    for (int pos = 0; pos < ctx_len; pos++) {
                        const uint16_t* row = kv + desc->kv_index(iv != 0, kh, pos, 0, src_max_l);
                        if (kv_int8) {
                            quant_head_i8(&st.full_kv_i8[(hbase + pos) * DH], st.full_kv_scale[hbase + pos], row, DH);
                        } else {
                            std::memcpy(&st.full_kv_bf16[(hbase + pos) * DH], row, (size_t)DH * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
    }
}

void lfm3_batch8_ctx::export_slot(int slot,
                                  std::vector<buffer<bf16>>& conv_hist,
                                  const std::vector<int>& conv_index,
                                  std::vector<buffer<bf16>>& kv_cache,
                                  uint32_t dst_max_l) const {
    const slot_state& st = slots[slot];
    if (st.conv_ring.empty()) {
        for (auto& h : conv_hist) h.memset((bf16)0.0f);
        return;
    }
    const int ctx_len = st.ctx;
    const uint32_t D = desc->D, R = desc->conv_kernel - 1, W = desc->sliding_window;
    const uint32_t nkv = desc->num_kv_heads, DH = desc->DH;

    for (uint32_t li = 0; li < desc->num_hidden_layers; li++) {
        const int ci = conv_slot_idx[li];
        if (ci < 0) continue;
        const uint16_t* src = &st.conv_ring[(size_t)ci * R * D];
        uint16_t* dst = u16p(conv_hist[conv_index[li]].data());
        for (uint32_t j = 0; j < R; j++) {
            const uint32_t rslot = ((uint32_t)ctx_len + j) % R;
            std::memcpy(dst + (size_t)j * D, src + (size_t)rslot * D, (size_t)D * sizeof(uint16_t));
        }
    }
    for (uint32_t li = 0; li < desc->num_hidden_layers; li++) {
        if (!desc->is_attn_layer(li)) continue;
        uint16_t* kv = u16p(kv_cache[li].data());
        if (swa_slot_idx[li] >= 0) {
            const int si = swa_slot_idx[li];
            const int lo = std::max(0, ctx_len - (int)W);
            for (int iv = 0; iv < 2; iv++) {
                for (uint32_t kh = 0; kh < nkv; kh++) {
                    const uint16_t* src = &st.swa_kv[(((size_t)si * 2 + iv) * nkv + kh) * W * DH];
                    for (int pos = lo; pos < ctx_len; pos++) {
                        std::memcpy(kv + desc->kv_index(iv != 0, kh, pos, 0, dst_max_l),
                                    src + (size_t)(pos % W) * DH, (size_t)DH * sizeof(uint16_t));
                    }
                }
            }
        } else {
            const int fi = full_slot_idx[li];
            for (int iv = 0; iv < 2; iv++) {
                for (uint32_t kh = 0; kh < nkv; kh++) {
                    const size_t hbase = (((size_t)fi * 2 + iv) * nkv + kh) * MAX_L;
                    for (int pos = 0; pos < ctx_len; pos++) {
                        uint16_t* dst = kv + desc->kv_index(iv != 0, kh, pos, 0, dst_max_l);
                        if (kv_int8) {
                            const float sc = st.full_kv_scale[hbase + pos];
                            const int8_t* q = &st.full_kv_i8[(hbase + pos) * DH];
                            for (uint32_t d = 0; d < DH; d++) dst[d] = f2bf((float)q[d] * sc);
                        } else {
                            std::memcpy(dst, &st.full_kv_bf16[(hbase + pos) * DH], (size_t)DH * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
    }
}

void lfm3_batch8_ctx::build_weights(const std::vector<lfm3_layer_weights>& layers,
                                    const lfm3_cpu::qmat& lm_head,
                                    const buffer<bf16>& final_norm) {
    (void)final_norm;
    const uint32_t L = desc->num_hidden_layers;
    const uint32_t half_L = L / 2;
    ns->lproj.resize(L);

    // Measure exact BO sizes for body0 (layers 0..half_L-1) and body1 (layers half_L..L-1)
    size_t sz[2] = {0, 0};
    auto add_q40_1split = [&](NpuState::proj_desc& pd, int bo_idx, int total_rb, int ncb) {
        pd.bo_idx = bo_idx;
        pd.base_off = sz[bo_idx];
        pd.splits = 1;
        pd.ng = total_rb / CH;
        pd.ncb[0] = ncb;
        pd.cb0[0] = 0;
        pd.ch_bytes[0] = (size_t)pd.ng * ncb * UNIT;
        pd.is_q41 = false;
        for (int c = 0; c < CH; c++) pd.ch_off[c] = (size_t)c * pd.ch_bytes[0];
        sz[bo_idx] += (size_t)CH * pd.ch_bytes[0];
    };
    auto add_down_4split = [&](NpuState::proj_desc& pd, int bo_idx, int total_rb, int total_cb) {
        // total_rb = 64, total_cb = 30 -> 4 splits of 4 channels x 16 rb; cb ranges [0..7], [8..15], [16..23], [24..29]
        pd.bo_idx = bo_idx;
        pd.base_off = sz[bo_idx];
        pd.splits = 4;
        pd.ng = total_rb / 4; // 16
        pd.is_q41 = false;
        const int ncb_s[4] = {8, 8, 8, total_cb - 24};
        const int cb0_s[4] = {0, 8, 16, 24};
        size_t off = 0;
        for (int s = 0; s < 4; s++) {
            pd.ncb[s] = ncb_s[s];
            pd.cb0[s] = cb0_s[s];
            pd.ch_bytes[s] = (size_t)pd.ng * ncb_s[s] * UNIT;
            for (int sc = 0; sc < 4; sc++) {
                pd.ch_off[s * 4 + sc] = off;
                off += pd.ch_bytes[s];
            }
        }
        sz[bo_idx] += off;
    };

    const int D_rb = desc->D / QB_ROWS;              // 64
    const int D_cb = desc->D / QB_COLS;              // 8
    const int I_rb = desc->intermediate_size / QB_ROWS; // 240
    const int I_cb = desc->intermediate_size / QB_COLS; // 30
    const int qkv_rb = (desc->DQ + desc->DK + desc->DV) / QB_ROWS; // 96

    for (uint32_t li = 0; li < L; li++) {
        const int bi = li < half_L ? 0 : 1;
        auto& lp = ns->lproj[li];
        if (layers[li].is_attn()) {
            add_q40_1split(lp.p0, bi, qkv_rb, D_cb);
            add_q40_1split(lp.p1, bi, D_rb, D_cb);
        } else {
            add_q40_1split(lp.p0, bi, 3 * D_rb, D_cb);
            add_q40_1split(lp.p1, bi, D_rb, D_cb);
        }
        add_q40_1split(lp.upgate, bi, 2 * I_rb, D_cb);
        add_down_4split(lp.down, bi, D_rb, I_cb);
    }

    // lm_head: vocab_padded (129024) -> 4032 row-blocks -> 252 rb/ch * 16 ch, each rb = 1 mins unit + 8 Q4_0 units
    const int vp = ((desc->vocab_size + desc->D - 1) / desc->D) * desc->D;
    const int lm_rb = vp / QB_ROWS; // 4032
    {
        auto& lm = ns->lm_proj;
        lm.bo_idx = 2;
        lm.base_off = 0;
        lm.splits = 1;
        lm.ng = lm_rb / CH; // 252
        lm.ncb[0] = D_cb;   // 8
        lm.cb0[0] = 0;
        lm.ch_bytes[0] = (size_t)lm.ng * (1 + D_cb) * UNIT;
        lm.is_q41 = true;
        for (int c = 0; c < CH; c++) lm.ch_off[c] = (size_t)c * lm.ch_bytes[0];
    }
    const size_t lm_sz = (size_t)CH * ns->lm_proj.ch_bytes[0];

    ns->w_body0 = ns->a_pst.create_bo_buffer<u8>(sz[0]);
    ns->w_body1 = ns->a_pst.create_bo_buffer<u8>(sz[1]);
    ns->w_lm    = ns->a_pst.create_bo_buffer<u8>(lm_sz);

    uint8_t* bo_ptr[3] = {ns->w_body0.data(), ns->w_body1.data(), ns->w_lm.data()};

    auto pack_1split_mat = [&](const NpuState::proj_desc& pd, const qmat& m) {
        uint8_t* base = bo_ptr[pd.bo_idx] + pd.base_off;
        const int ncb = pd.ncb[0];
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int rb = 0; rb < CH * pd.ng; rb++) {
            const int c = rb / pd.ng, g = rb % pd.ng;
            uint8_t* dst = base + pd.ch_off[c] + (size_t)g * ncb * UNIT;
            for (int cb = 0; cb < ncb; cb++)
                pack_q40_unit(dst + (size_t)cb * UNIT, m.block(rb, cb), false);
        }
    };

    auto pack_stacked_qkv = [&](const NpuState::proj_desc& pd, const qmat& mq, const qmat& mk, const qmat& mv) {
        uint8_t* base = bo_ptr[pd.bo_idx] + pd.base_off;
        const int ncb = pd.ncb[0];
        const int rb_q = mq.row_blocks(), rb_k = mk.row_blocks();
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int rb = 0; rb < CH * pd.ng; rb++) {
            const int c = rb / pd.ng, g = rb % pd.ng;
            uint8_t* dst = base + pd.ch_off[c] + (size_t)g * ncb * UNIT;
            const qmat* src = rb < rb_q ? &mq : (rb < rb_q + rb_k ? &mk : &mv);
            const int lrb = rb < rb_q ? rb : (rb < rb_q + rb_k ? rb - rb_q : rb - rb_q - rb_k);
            for (int cb = 0; cb < ncb; cb++)
                pack_q40_unit(dst + (size_t)cb * UNIT, src->block(lrb, cb), false);
        }
    };

    auto pack_stacked_upgate = [&](const NpuState::proj_desc& pd, const qmat& m_up, const qmat& m_gate) {
        uint8_t* base = bo_ptr[pd.bo_idx] + pd.base_off;
        const int ncb = pd.ncb[0];
        const int half_rb = m_up.row_blocks();
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int rb = 0; rb < CH * pd.ng; rb++) {
            const int c = rb / pd.ng, g = rb % pd.ng;
            uint8_t* dst = base + pd.ch_off[c] + (size_t)g * ncb * UNIT;
            const qmat& src = rb < half_rb ? m_up : m_gate;
            const int lrb = rb < half_rb ? rb : rb - half_rb;
            for (int cb = 0; cb < ncb; cb++)
                pack_q40_unit(dst + (size_t)cb * UNIT, src.block(lrb, cb), false);
        }
    };

    auto pack_down4 = [&](const NpuState::proj_desc& pd, const qmat& m) {
        uint8_t* base = bo_ptr[pd.bo_idx] + pd.base_off;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int c = 0; c < CH; c++) {
            const int s = c / 4, sc = c % 4;
            const int ncb = pd.ncb[s], cb0 = pd.cb0[s];
            for (int g = 0; g < pd.ng; g++) {
                const int rb = sc * pd.ng + g;
                uint8_t* dst = base + pd.ch_off[c] + (size_t)g * ncb * UNIT;
                for (int cb = 0; cb < ncb; cb++)
                    pack_q40_unit(dst + (size_t)cb * UNIT, m.block(rb, cb0 + cb), false);
            }
        }
    };

    for (uint32_t li = 0; li < L; li++) {
        const auto& w = layers[li];
        const auto& lp = ns->lproj[li];
        if (w.is_attn()) {
            pack_stacked_qkv(lp.p0, w.q_proj, w.k_proj, w.v_proj);
            pack_1split_mat(lp.p1, w.o_proj);
        } else {
            pack_1split_mat(lp.p0, w.conv_in);
            pack_1split_mat(lp.p1, w.conv_out);
        }
        pack_stacked_upgate(lp.upgate, w.w3, w.w1);
        pack_down4(lp.down, w.w2);
    }

    // Pack lm_head (Q4_1: 1 mins unit + 8 signed Q4_0 units per row-block; padded rows are zeroed)
    {
        const auto& lm = ns->lm_proj;
        const int real_rb = lm_head.row_blocks();
        const int ncb = lm.ncb[0];
        uint8_t* base = bo_ptr[2];
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int rb = 0; rb < lm_rb; rb++) {
            const int c = rb / lm.ng, g = rb % lm.ng;
            uint8_t* dst = base + lm.ch_off[c] + (size_t)g * (1 + ncb) * UNIT;
            if (rb < real_rb) {
                pack_q41_mins_unit(dst, lm_head, rb);
                for (int cb = 0; cb < ncb; cb++)
                    pack_q40_unit(dst + (size_t)(1 + cb) * UNIT, lm_head.block(rb, cb), true);
            } else {
                std::memset(dst, 0, (size_t)(1 + ncb) * UNIT);
            }
        }
    }

    ns->w_body0.sync_to_device();
    ns->w_body1.sync_to_device();
    ns->w_lm.sync_to_device();

    uint64_t cap[4] = {};
    ns->capture_addrs(ns->w_body0, ns->w_body1, ns->w_lm, cap);
    ns->d_io = cap[0];
    ns->d_bo[0] = cap[1];
    ns->d_bo[1] = cap[2];
    ns->d_bo[2] = cap[3];
    ready = true;
    header_print("FLM", "lfm3 batch8: persistent 16-ch B=1..8 NPU ready (" +
                        std::to_string((sz[0] + sz[1] + lm_sz) / (1024 * 1024)) + " MiB packed, KV=" +
                        (kv_int8 ? "INT8" : "BF16") + ", SWA=256-ring)");
}

void lfm3_batch8_ctx::decode_batch(const int* slot_ids, const int* token_ids, int B,
                                   const std::vector<lfm3_layer_weights>& layers,
                                   const Embedding& embedding,
                                   const buffer<bf16>& final_norm,
                                   uint16_t* out_logits) {
    if (!ready || !ns || ns->pst_wedged) throw std::runtime_error("lfm3 batch8: engine is not ready");
    if (B < 1 || B > MAX_B) throw std::runtime_error("lfm3 batch8: B out of range");

    const uint32_t D = desc->D, I = desc->intermediate_size, DH = desc->DH;
    const uint32_t nh = desc->num_heads, nkv = desc->num_kv_heads;
    const uint32_t DQ = desc->DQ, DK = desc->DK, DV = desc->DV;
    const uint32_t K = desc->conv_kernel, R = K - 1, W = desc->sliding_window;
    const int rep = (int)(nh / nkv); // 4
    const float attn_scale = 1.0f / std::sqrt((float)DH);

    // 1. Gather embeddings for all B active tokens (reject duplicate slots)
    const auto tg0 = clk::now();
    uint32_t seen_slots = 0;
    for (int b = 0; b < B; b++) {
        const int s = slot_ids[b];
        if (s < 0 || s >= MAX_B) throw std::runtime_error("lfm3 batch8: slot id out of range");
        if (seen_slots & (1u << s)) throw std::runtime_error("lfm3 batch8: duplicate slot id in batch");
        seen_slots |= (1u << s);
        if (slots[s].conv_ring.empty()) reset_slot(s);
        if ((uint32_t)(slots[s].ctx + 1) > MAX_L)
            throw std::runtime_error("lfm3 batch8: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
        if (token_ids[b] < 0 || (uint32_t)token_ids[b] >= desc->vocab_size)
            throw std::runtime_error("lfm3 batch8: token id out of range");
        std::memcpy(&ns->x_res[(size_t)b * D], u16p(embedding.w.data()) + (size_t)token_ids[b] * D, (size_t)D * sizeof(uint16_t));
    }
    ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - tg0).count();

    bool rope_ready[2] = {false, false};
    auto& rope_cos_k = ns->rope_cos_k;
    auto& rope_sin_k = ns->rope_sin_k;

    for (uint32_t li = 0; li < desc->num_hidden_layers; li++) {
        const lfm3_layer_weights& w = layers[li];
        const auto& lp = ns->lproj[li];

        // Operator RMSNorm for all B tokens
        {
            const auto t0 = clk::now();
            rms_norm_rows(ns->h_norm.data(), ns->x_res.data(), u16p(w.operator_norm.data()), B, D, desc->eps);
            ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }

        if (!w.is_attn()) {
            // ---- CONV LAYER ----
            ns->exec_proj(lp.p0, ns->h_norm.data(), D, B);
            const auto tc0 = clk::now();
            unpack_y_bf16(ns->bcx_qkv.data(), 3 * D, reinterpret_cast<const float*>(ns->io.data() + Y_BUF), lp.p0.ng, B, 3 * D);

            const int ci = conv_slot_idx[li];
            const uint16_t* taps_kd = w.conv_taps_kd.data(); // [K][D]
            #pragma omp parallel for num_threads(host_threads()) schedule(static) if(B >= 4)
            for (int b = 0; b < B; b++) {
                slot_state& st = slots[slot_ids[b]];
                const uint32_t pos = (uint32_t)st.ctx;
                const uint32_t write_slot = pos % R;
                uint16_t* ring = &st.conv_ring[(size_t)ci * R * D];
                const uint16_t* b_row = &ns->bcx_qkv[(size_t)b * 3 * D];
                const uint16_t* c_row = b_row + D;
                const uint16_t* x_row = b_row + 2 * D;
                uint16_t* y_row = &ns->mix_out[(size_t)b * D];

                // Oldest-to-newest ring slot pointers: slot (pos + j) % R for j = 0..R-1
                const uint16_t* hist_ptrs[8];
                for (uint32_t j = 0; j < R; j++) hist_ptrs[j] = ring + (size_t)((pos + j) % R) * D;
                uint16_t* dst_slot = ring + (size_t)write_slot * D;

                for (uint32_t d = 0; d < D; d += 16) {
                    __m512 bx_new = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(b_row + d), bf16_to_f32_16(x_row + d)));
                    __m512 acc = _mm512_mul_ps(bf16_to_f32_16(taps_kd + (size_t)(K - 1) * D + d), bx_new);
                    for (uint32_t j = 0; j < R; j++) {
                        acc = _mm512_fmadd_ps(bf16_to_f32_16(taps_kd + (size_t)j * D + d),
                                              bf16_to_f32_16(hist_ptrs[j] + d), acc);
                    }
                    f32_to_bf16_16(dst_slot + d, bx_new);
                    __m512 conv_bf = round_bf16_f32_16(acc);
                    f32_to_bf16_16(y_row + d, _mm512_mul_ps(bf16_to_f32_16(c_row + d), conv_bf));
                }
            }
            ns->prof_conv_ms += std::chrono::duration<double, std::milli>(clk::now() - tc0).count();

            ns->exec_proj(lp.p1, ns->mix_out.data(), D, B);
        } else {
            // ---- ATTENTION LAYER (SWA or FULL) ----
            ns->exec_proj(lp.p0, ns->h_norm.data(), D, B);
            const auto ta0 = clk::now();
            const int qkv_w = DQ + DK + DV;
            unpack_y_bf16(ns->bcx_qkv.data(), qkv_w, reinterpret_cast<const float*>(ns->io.data() + Y_BUF), lp.p0.ng, B, qkv_w);

            const bool is_swa = (w.kind == lfm3_block_kind::sliding_attention);
            const int kidx = is_swa ? 1 : 0;
            if (!rope_ready[kidx]) {
                for (int b = 0; b < B; b++) {
                    desc->rope_cos_sin(w.kind, slots[slot_ids[b]].ctx,
                                       &rope_cos_k[kidx][(size_t)b * (DH / 2)],
                                       &rope_sin_k[kidx][(size_t)b * (DH / 2)]);
                }
                rope_ready[kidx] = true;
            }

            // Compute attention gates [B][nh] from h_norm + gate_proj_f32
            const float* gw = w.gate_proj_f32.data();
            for (int b = 0; b < B; b++) {
                const uint16_t* hb = &ns->h_norm[(size_t)b * D];
                for (uint32_t hd = 0; hd < nh; hd++) {
                    const float* gwh = gw + (size_t)hd * D;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 32) {
                        a0 = _mm512_fmadd_ps(bf16_to_f32_16(hb + k), _mm512_loadu_ps(gwh + k), a0);
                        a1 = _mm512_fmadd_ps(bf16_to_f32_16(hb + k + 16), _mm512_loadu_ps(gwh + k + 16), a1);
                    }
                    ns->gates_f[(size_t)b * nh + hd] = bf2f(f2bf(sigmoidf(bf2f(f2bf(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)))))));
                }
            }

            // Grouped GQA Flash-Decode Attention across (b in 0..B-1, kh in 0..3):
            // Reads K and V ONCE per KV head for all 4 query heads (4x KV bandwidth reuse!).
            const int si = swa_slot_idx[li];
            const int fi = full_slot_idx[li];
            const uint16_t* qn = u16p(w.q_norm.data());
            const uint16_t* kn = u16p(w.k_norm.data());
            int max_ctx_b = 0;
            for (int b = 0; b < B; b++) max_ctx_b = std::max(max_ctx_b, slots[slot_ids[b]].ctx);
            const bool use_omp_attn = (B >= 2) || (!is_swa && max_ctx_b >= 512);
            const int total_pairs = B * (int)nkv;
            if (!is_swa || W > 256) {
                const size_t need = (size_t)4 * (size_t)(is_swa ? W : (max_ctx_b + 1));
                for (int bi = 0; bi < total_pairs; bi++) {
                    if (ns->attn_scores_pool[bi].size() < need) ns->attn_scores_pool[bi].resize(need);
                }
            }

            #pragma omp parallel for num_threads(host_threads()) schedule(dynamic, 1) if(use_omp_attn)
            for (int bi = 0; bi < total_pairs; bi++) {
                const int b = bi / (int)nkv;
                const int kh = bi % (int)nkv;
                slot_state& st = slots[slot_ids[b]];
                const int pos = st.ctx;
                uint16_t* qkv_b = &ns->bcx_qkv[(size_t)b * qkv_w];
                uint16_t* q_grp = qkv_b + (size_t)(kh * rep) * DH;
                uint16_t* k_ptr = qkv_b + DQ + (size_t)kh * DH;
                const uint16_t* v_ptr = qkv_b + DQ + DK + (size_t)kh * DH;
                const float* cosv = &rope_cos_k[kidx][(size_t)b * (DH / 2)];
                const float* sinv = &rope_sin_k[kidx][(size_t)b * (DH / 2)];

                // Q/K norm + RoPE
                alignas(64) float qf[4][128];
                for (int g = 0; g < rep; g++) {
                    uint16_t* qh = q_grp + (size_t)g * DH;
                    rms_norm_vec(qh, qh, qn, DH, desc->eps);
                    rope_head(qh, cosv, sinv, DH);
                    for (uint32_t d = 0; d < DH; d += 16)
                        _mm512_store_ps(&qf[g][d], _mm512_mul_ps(bf16_to_f32_16(qh + d), _mm512_set1_ps(attn_scale)));
                }
                rms_norm_vec(k_ptr, k_ptr, kn, DH, desc->eps);
                rope_head(k_ptr, cosv, sinv, DH);

                // Append K, V to slot KV cache & compute attention over visible window
                const int lo = is_swa ? std::max(0, pos - (int)W + 1) : 0;
                const int len = pos - lo + 1;

                alignas(64) float acc[4][128];
                std::memset(acc, 0, sizeof(acc));
                float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                alignas(64) float sc_stack[4 * 256];
                float* sc_buf = (is_swa && len <= 256) ? sc_stack : ns->attn_scores_pool[bi].data();

                    if (is_swa) {
                        uint16_t* k_ring = &st.swa_kv[(((size_t)si * 2 + 0) * nkv + kh) * W * DH];
                        uint16_t* v_ring = &st.swa_kv[(((size_t)si * 2 + 1) * nkv + kh) * W * DH];
                        std::memcpy(k_ring + (size_t)(pos % W) * DH, k_ptr, (size_t)DH * sizeof(uint16_t));
                        std::memcpy(v_ring + (size_t)(pos % W) * DH, v_ptr, (size_t)DH * sizeof(uint16_t));

                        for (int j = 0; j < len; j++) {
                            const uint16_t* kj = k_ring + (size_t)((lo + j) % W) * DH;
                            __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 kv = bf16_to_f32_16(kj + d);
                                d0 = _mm512_fmadd_ps(_mm512_load_ps(&qf[0][d]), kv, d0);
                                d1 = _mm512_fmadd_ps(_mm512_load_ps(&qf[1][d]), kv, d1);
                                d2 = _mm512_fmadd_ps(_mm512_load_ps(&qf[2][d]), kv, d2);
                                d3 = _mm512_fmadd_ps(_mm512_load_ps(&qf[3][d]), kv, d3);
                            }
                            const float s0 = _mm512_reduce_add_ps(d0), s1 = _mm512_reduce_add_ps(d1);
                            const float s2 = _mm512_reduce_add_ps(d2), s3 = _mm512_reduce_add_ps(d3);
                            sc_buf[0 * len + j] = s0; if (s0 > mx[0]) mx[0] = s0;
                            sc_buf[1 * len + j] = s1; if (s1 > mx[1]) mx[1] = s1;
                            sc_buf[2 * len + j] = s2; if (s2 > mx[2]) mx[2] = s2;
                            sc_buf[3 * len + j] = s3; if (s3 > mx[3]) mx[3] = s3;
                        }
                        for (int g = 0; g < 4; g++) {
                            float sm = 0.0f;
                            for (int j = 0; j < len; j++) { const float e = std::exp(sc_buf[(size_t)g * len + j] - mx[g]); sc_buf[(size_t)g * len + j] = e; sm += e; }
                            sum[g] = 1.0f / sm;
                        }
                        for (int j = 0; j < len; j++) {
                            const uint16_t* vj = v_ring + (size_t)((lo + j) % W) * DH;
                            const __m512 p0 = _mm512_set1_ps(sc_buf[0 * len + j] * sum[0]);
                            const __m512 p1 = _mm512_set1_ps(sc_buf[1 * len + j] * sum[1]);
                            const __m512 p2 = _mm512_set1_ps(sc_buf[2 * len + j] * sum[2]);
                            const __m512 p3 = _mm512_set1_ps(sc_buf[3 * len + j] * sum[3]);
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 vv = bf16_to_f32_16(vj + d);
                                _mm512_store_ps(&acc[0][d], _mm512_fmadd_ps(p0, vv, _mm512_load_ps(&acc[0][d])));
                                _mm512_store_ps(&acc[1][d], _mm512_fmadd_ps(p1, vv, _mm512_load_ps(&acc[1][d])));
                                _mm512_store_ps(&acc[2][d], _mm512_fmadd_ps(p2, vv, _mm512_load_ps(&acc[2][d])));
                                _mm512_store_ps(&acc[3][d], _mm512_fmadd_ps(p3, vv, _mm512_load_ps(&acc[3][d])));
                            }
                        }
                    } else if (!kv_int8) {
                        const size_t kbase = (((size_t)fi * 2 + 0) * nkv + kh) * MAX_L;
                        const size_t vbase = (((size_t)fi * 2 + 1) * nkv + kh) * MAX_L;
                        uint16_t* k_arr = &st.full_kv_bf16[kbase * DH];
                        uint16_t* v_arr = &st.full_kv_bf16[vbase * DH];
                        std::memcpy(k_arr + (size_t)pos * DH, k_ptr, (size_t)DH * sizeof(uint16_t));
                        std::memcpy(v_arr + (size_t)pos * DH, v_ptr, (size_t)DH * sizeof(uint16_t));

                        for (int j = 0; j < len; j++) {
                            const uint16_t* kj = k_arr + (size_t)j * DH;
                            __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 kv = bf16_to_f32_16(kj + d);
                                d0 = _mm512_fmadd_ps(_mm512_load_ps(&qf[0][d]), kv, d0);
                                d1 = _mm512_fmadd_ps(_mm512_load_ps(&qf[1][d]), kv, d1);
                                d2 = _mm512_fmadd_ps(_mm512_load_ps(&qf[2][d]), kv, d2);
                                d3 = _mm512_fmadd_ps(_mm512_load_ps(&qf[3][d]), kv, d3);
                            }
                            const float s0 = _mm512_reduce_add_ps(d0), s1 = _mm512_reduce_add_ps(d1);
                            const float s2 = _mm512_reduce_add_ps(d2), s3 = _mm512_reduce_add_ps(d3);
                            sc_buf[0 * len + j] = s0; if (s0 > mx[0]) mx[0] = s0;
                            sc_buf[1 * len + j] = s1; if (s1 > mx[1]) mx[1] = s1;
                            sc_buf[2 * len + j] = s2; if (s2 > mx[2]) mx[2] = s2;
                            sc_buf[3 * len + j] = s3; if (s3 > mx[3]) mx[3] = s3;
                        }
                        for (int g = 0; g < 4; g++) {
                            float sm = 0.0f;
                            for (int j = 0; j < len; j++) { const float e = std::exp(sc_buf[(size_t)g * len + j] - mx[g]); sc_buf[(size_t)g * len + j] = e; sm += e; }
                            sum[g] = 1.0f / sm;
                        }
                        for (int j = 0; j < len; j++) {
                            const uint16_t* vj = v_arr + (size_t)j * DH;
                            const __m512 p0 = _mm512_set1_ps(sc_buf[0 * len + j] * sum[0]);
                            const __m512 p1 = _mm512_set1_ps(sc_buf[1 * len + j] * sum[1]);
                            const __m512 p2 = _mm512_set1_ps(sc_buf[2 * len + j] * sum[2]);
                            const __m512 p3 = _mm512_set1_ps(sc_buf[3 * len + j] * sum[3]);
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 vv = bf16_to_f32_16(vj + d);
                                _mm512_store_ps(&acc[0][d], _mm512_fmadd_ps(p0, vv, _mm512_load_ps(&acc[0][d])));
                                _mm512_store_ps(&acc[1][d], _mm512_fmadd_ps(p1, vv, _mm512_load_ps(&acc[1][d])));
                                _mm512_store_ps(&acc[2][d], _mm512_fmadd_ps(p2, vv, _mm512_load_ps(&acc[2][d])));
                                _mm512_store_ps(&acc[3][d], _mm512_fmadd_ps(p3, vv, _mm512_load_ps(&acc[3][d])));
                            }
                        }
                    } else {
                        // INT8 Full-Attn KV cache (2x less KV bandwidth & RAM!)
                        const size_t kbase = (((size_t)fi * 2 + 0) * nkv + kh) * MAX_L;
                        const size_t vbase = (((size_t)fi * 2 + 1) * nkv + kh) * MAX_L;
                        int8_t* k_arr = &st.full_kv_i8[kbase * DH];
                        int8_t* v_arr = &st.full_kv_i8[vbase * DH];
                        float* k_sc = &st.full_kv_scale[kbase];
                        float* v_sc = &st.full_kv_scale[vbase];
                        quant_head_i8(k_arr + (size_t)pos * DH, k_sc[pos], k_ptr, DH);
                        quant_head_i8(v_arr + (size_t)pos * DH, v_sc[pos], v_ptr, DH);

                        for (int j = 0; j < len; j++) {
                            const int8_t* kj = k_arr + (size_t)j * DH;
                            const float ks = k_sc[j];
                            __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 kv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kj + d))));
                                d0 = _mm512_fmadd_ps(_mm512_load_ps(&qf[0][d]), kv, d0);
                                d1 = _mm512_fmadd_ps(_mm512_load_ps(&qf[1][d]), kv, d1);
                                d2 = _mm512_fmadd_ps(_mm512_load_ps(&qf[2][d]), kv, d2);
                                d3 = _mm512_fmadd_ps(_mm512_load_ps(&qf[3][d]), kv, d3);
                            }
                            const float s0 = _mm512_reduce_add_ps(d0) * ks, s1 = _mm512_reduce_add_ps(d1) * ks;
                            const float s2 = _mm512_reduce_add_ps(d2) * ks, s3 = _mm512_reduce_add_ps(d3) * ks;
                            sc_buf[0 * len + j] = s0; if (s0 > mx[0]) mx[0] = s0;
                            sc_buf[1 * len + j] = s1; if (s1 > mx[1]) mx[1] = s1;
                            sc_buf[2 * len + j] = s2; if (s2 > mx[2]) mx[2] = s2;
                            sc_buf[3 * len + j] = s3; if (s3 > mx[3]) mx[3] = s3;
                        }
                        for (int g = 0; g < 4; g++) {
                            float sm = 0.0f;
                            for (int j = 0; j < len; j++) { const float e = std::exp(sc_buf[(size_t)g * len + j] - mx[g]); sc_buf[(size_t)g * len + j] = e; sm += e; }
                            sum[g] = 1.0f / sm;
                        }
                        for (int j = 0; j < len; j++) {
                            const int8_t* vj = v_arr + (size_t)j * DH;
                            const float vs = v_sc[j];
                            const __m512 p0 = _mm512_set1_ps(sc_buf[0 * len + j] * sum[0] * vs);
                            const __m512 p1 = _mm512_set1_ps(sc_buf[1 * len + j] * sum[1] * vs);
                            const __m512 p2 = _mm512_set1_ps(sc_buf[2 * len + j] * sum[2] * vs);
                            const __m512 p3 = _mm512_set1_ps(sc_buf[3 * len + j] * sum[3] * vs);
                            for (uint32_t d = 0; d < DH; d += 16) {
                                __m512 vv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vj + d))));
                                _mm512_store_ps(&acc[0][d], _mm512_fmadd_ps(p0, vv, _mm512_load_ps(&acc[0][d])));
                                _mm512_store_ps(&acc[1][d], _mm512_fmadd_ps(p1, vv, _mm512_load_ps(&acc[1][d])));
                                _mm512_store_ps(&acc[2][d], _mm512_fmadd_ps(p2, vv, _mm512_load_ps(&acc[2][d])));
                                _mm512_store_ps(&acc[3][d], _mm512_fmadd_ps(p3, vv, _mm512_load_ps(&acc[3][d])));
                            }
                        }
                    }

                // Apply per-head sigmoid gate and write to mix_out[b][DQ]
                for (int g = 0; g < 4; g++) {
                    const int hd = kh * rep + g;
                    const __m512 vg = _mm512_set1_ps(ns->gates_f[(size_t)b * nh + hd]);
                    uint16_t* dst_o = &ns->mix_out[(size_t)b * DQ + (size_t)hd * DH];
                    for (uint32_t d = 0; d < DH; d += 16)
                        f32_to_bf16_16(dst_o + d, _mm512_mul_ps(round_bf16_f32_16(_mm512_load_ps(&acc[g][d])), vg));
                }
            }
            ns->prof_attn_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();

            ns->exec_proj(lp.p1, ns->mix_out.data(), D, B);
        }

        // Unpack out_proj/o_proj + post_operator_norm + residual + ffn_norm
        {
            const auto t0 = clk::now();
            unpack_y_bf16(ns->o_tmp.data(), D, reinterpret_cast<const float*>(ns->io.data() + Y_BUF), lp.p1.ng, B, D);
            rms_norm_residual_rows(ns->x_res.data(), ns->o_tmp.data(), u16p(w.post_operator_norm.data()), B, D, desc->eps);
            rms_norm_rows(ns->h_norm.data(), ns->x_res.data(), u16p(w.ffn_norm.data()), B, D, desc->eps);
            ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }

        // ---- FFN: fused up+gate -> SwiGLU -> down(4-split) ----
        ns->exec_proj(lp.upgate, ns->h_norm.data(), D, B);
        {
            const auto t0 = clk::now();
            unpack_y_bf16(ns->up_gate.data(), 2 * I, reinterpret_cast<const float*>(ns->io.data() + Y_BUF), lp.upgate.ng, B, 2 * I);
            #pragma omp parallel for num_threads(host_threads()) schedule(static) if(B >= 4)
            for (int b = 0; b < B; b++) {
                const uint16_t* up_r = &ns->up_gate[(size_t)b * 2 * I];
                const uint16_t* gt_r = up_r + I;
                uint16_t* h_r = &ns->hid[(size_t)b * I];
                const __m512 one = _mm512_set1_ps(1.0f);
                const __m512 zero = _mm512_setzero_ps();
                for (uint32_t i = 0; i < I; i += 16) {
                    __m512 g = bf16_to_f32_16(gt_r + i);
                    __m512 e = fast_exp_ps(_mm512_sub_ps(zero, g));
                    __m512 sg = round_bf16_f32_16(_mm512_div_ps(g, _mm512_add_ps(one, e)));
                    f32_to_bf16_16(h_r + i, _mm512_mul_ps(sg, bf16_to_f32_16(up_r + i)));
                }
            }
            ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }

        ns->exec_proj(lp.down, ns->hid.data(), I, B);
        {
            const auto t0 = clk::now();
            unpack_down4_bf16(ns->o_tmp.data(), D, reinterpret_cast<const float*>(ns->io.data() + Y_BUF), lp.down.ng, B);
            rms_norm_residual_rows(ns->x_res.data(), ns->o_tmp.data(), u16p(w.post_ffn_norm.data()), B, D, desc->eps);
            ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }
    }

    // Final norm + Q4_1 lm_head (with exact 2-limb bf16 hi+lo per-group x sums)
    uint16_t xs_hi_lo[1024];
    std::memset(xs_hi_lo, 0, sizeof(xs_hi_lo));
    {
        const auto t0 = clk::now();
        rms_norm_rows(ns->h_norm.data(), ns->x_res.data(), u16p(final_norm.data()), B, D, desc->eps);
        for (int cb = 0; cb < (int)(D / 256); cb++) {
            for (int g = 0; g < 8; g++) {
                const int k0 = cb * 256 + g * 32;
                for (int b = 0; b < B; b++) {
                    const uint16_t* xr = &ns->h_norm[(size_t)b * D + k0];
                    __m512 s = _mm512_add_ps(bf16_to_f32_16(xr), bf16_to_f32_16(xr + 16));
                    const float sum_f = _mm512_reduce_add_ps(s);
                    const uint16_t hi = f2bf(sum_f);
                    const uint16_t lo = f2bf(sum_f - bf2f(hi));
                    const int idx = cb * 64 + g * 8 + b;
                    xs_hi_lo[idx] = hi;
                    xs_hi_lo[512 + idx] = lo;
                }
            }
        }
        ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }

    try {
        ns->exec_proj(ns->lm_proj, ns->h_norm.data(), D, B, xs_hi_lo);
    } catch (...) {
        if (ns->pst_wedged) ready = false;
        throw;
    }
    {
        const auto t0 = clk::now();
        unpack_y_bf16(out_logits, desc->vocab_size, reinterpret_cast<const float*>(ns->io.data() + Y_BUF),
                      ns->lm_proj.ng, B, desc->vocab_size);
        ns->prof_glue_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }

    for (int b = 0; b < B; b++) slots[slot_ids[b]].ctx += 1;
    ns->prof_steps++;
    ns->prof_tokens += B;
    // Refresh persistent NPU run before Linux amdxdna's ~2s per-run firmware watchdog (~0.15ms every ~35 steps).
    if (ns->pst_on && std::chrono::duration<double, std::milli>(clk::now() - ns->pst_t0).count() >= 1200.0) {
        ns->pst_end();
    }
}
