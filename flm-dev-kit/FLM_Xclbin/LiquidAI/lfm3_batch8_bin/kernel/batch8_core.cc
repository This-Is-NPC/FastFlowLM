// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stream core for LFM3-1.7B B=1..8 decode overlay.
// Every transfer on S2MM 1 is a 4608-byte unit; every output on MM2S 0 is a 256-float y unit
// (32 output rows x 8 tokens, layout [rt 4][token 8][row 8]).
//
// Ops (word 0 of header unit):
//   OP_SINK      (1): emit 1 dummy y unit (ends persistent run cleanly)
//   OP_POLL      (5): core (0,4) only: copy 4608 B command block to hub's tk buffer; if word[1]==1 (capture),
//                     wait for hub reply and emit 1 y unit carrying the 8 captured address words.
//   OP_PROJ8_Q40 (8): [1] ng (32-row blocks), [2] ncb (1..8 column blocks of 256 cols).
//                     Followed by ncb x-units ([x_hi 32x72B | x_lo 32x72B]) and ng*ncb Q4_0 weight units
//                     ([scales bf16[4][8][8] = 512B | qs int4[4][8][4][64] = 4096B], row-major [row 8][k 8]).
//   OP_PROJ8_Q41 (9): [1] ng, [2] ncb (<= 8); header offset 128 holds xs_hi bf16[ncb][8][8] (1024 B) and
//                     xs_lo bf16[ncb][8][8] (1024 B) per-group x sums. Followed by ncb x-units, then per group g:
//                     1 mins-unit (bf16[4][ncb][8][8] = 4096 B + 512 B pad) + ncb Q4_0 weight units.

#include <aie_api/aie.hpp>
#include <stdint.h>
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

using bf16 = bfloat16;
using bfp_vec = aie::block_vector<bfp16ebs8, 64>;

static constexpr int UNIT = 4608;
static constexpr int RING = 3;
static constexpr int Y_UNIT = 256;
static constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;
static constexpr int TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;
static constexpr int OP_SINK = 1, OP_POLL = 5, OP_PROJ8_Q40 = 8, OP_PROJ8_Q41 = 9;
static constexpr int X_HALF = 2304;    // 32 k8-tiles x 72 B
static constexpr int W_QS = 512;       // scales: 4 * 8 * 8 * 2 B

static inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

// Signed int8 mantissas (-8..+7 from unpacked int4) straight into bfp16ebs8 with exponent 133 (scale 2^0 = 1).
static inline __attribute__((always_inline)) v64bfp16ebs8 s8_bfp(aie::vector<int8, 64> m) {
    constexpr int e4 = static_cast<int>(133u * 0x01010101u);
    v64bfp16ebs8 b = insert(insert(v64bfp16ebs8{}, 0, e4), 1, e4);
    return insert(b, (v64int8)m);
}

// lane t * 8 + r = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

// lane t * 8 + r = v[t]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> splat8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}

static __attribute__((noinline)) void copy_bytes_64(uint8_t* __restrict dst, const uint8_t* __restrict src, int bytes) {
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < bytes; i += 64)
        aie::store_v(dst + i, aie::load_v<64>(src + i));
}

// Accumulate one 32x256 Q4_0 block against 8 tokens' [x_hi | x_lo] into acc[4][64] fp32.
static __attribute__((noinline)) void accum_q40_block(float* __restrict acc, const uint8_t* __restrict w, const uint8_t* __restrict xb) {
    const bf16* scales = reinterpret_cast<const bf16*>(w);
    const uint8_t* qs = w + W_QS;
    const uint8_t* xh = xb;
    const uint8_t* xl = xb + X_HALF;

    for (int rt = 0; rt < 4; rt++) {
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sh(reinterpret_cast<const bfp16ebs8*>(xh));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sl(reinterpret_cast<const bfp16ebs8*>(xl));
        aie::accum<accfloat, 64> acc_s;
        acc_s.from_vector(aie::load_v<64>(acc + 64 * rt));
        const uint8_t* qrt = qs + 1024 * rt;
        const bf16* sc_rt = scales + 64 * rt;

        for (int g = 0; g < 8; g++) {
            aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
            const uint8_t* qg = qrt + 128 * g;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < 4; kk++) {
                const aie::vector<int4, 64> nib = aie::load_v<64>(reinterpret_cast<const int4*>(qg + 32 * kk));
                const v64bfp16ebs8 wt = s8_bfp(aie::unpack(nib));
                p = mac_8x8_8x8T(sh.pop(), wt, p);
                p = mac_8x8_8x8T(sl.pop(), wt, p);
            }
            acc_s = bf16_limb::mac_f32_bf16_low<64>(acc_s, p.template to_vector<float>(), rep8(aie::load_v<8>(sc_rt + 8 * g)));
        }
        aie::store_v(acc + 64 * rt, acc_s.template to_vector<float>());
    }
}

// Initialize acc[4][64] from a Q4_1 mins unit: mins[rt 4][cb ncb][g 8][r 8] times xs_hi/xs_lo[cb][g][t 8].
static __attribute__((noinline)) void init_q41_mins(float* __restrict acc, const uint8_t* __restrict w, const bf16* __restrict xs, int ncb) {
    const bf16* mins = reinterpret_cast<const bf16*>(w);
    const bf16* xsh = xs;
    const bf16* xsl = xs + 512;
    for (int rt = 0; rt < 4; rt++) {
        aie::accum<accfloat, 64> acc_m = aie::zeros<accfloat, 64>();
        const bf16* mrt = mins + rt * 512;   // 8 cb * 8 g * 8 r = 512 bf16 per row-tile
        for (int cb = 0; cb < ncb; cb++) {
            for (int g = 0; g < 8; g++) {
                const int idx = cb * 64 + g * 8;
                const aie::vector<bf16, 64> m_rep = rep8(aie::load_v<8>(mrt + idx));
                acc_m = aie::mac(acc_m, splat8(aie::load_v<8>(xsh + idx)), m_rep);
                acc_m = aie::mac(acc_m, splat8(aie::load_v<8>(xsl + idx)), m_rep);
            }
        }
        aie::store_v(acc + 64 * rt, acc_m.template to_vector<float>());
    }
}

extern "C" void batch8_core(
    uint8_t* w0, uint8_t* w1, uint8_t* w2,
    float* y0, float* y1,
    uint8_t* x_buf, uint16_t* xs_buf, float* acc_buf,
    uint8_t* tk_buf, int32_t ch_id
) {
    (void)ch_id;
    uint8_t* const w_ring[RING] = {w0, w1, w2};
    float* const y_ring[2] = {y0, y1};
    int wi = 0, yi = 0;

    auto take_w = [&]() -> const uint8_t* {
        _lock_acquire(W_CONS);
        mem_barrier();
        return w_ring[wi];
    };
    auto drop_w = [&]() {
        mem_barrier();
        _lock_release(W_PROD);
        wi = (wi + 1 == RING) ? 0 : wi + 1;
    };
    auto emit_y = [&](const float* src) {
        _lock_acquire(Y_PROD);
        mem_barrier();
        float* dst = y_ring[yi];
        AIE_LOOP_NO_UNROLL
        for (int i = 0; i < Y_UNIT; i += 16) aie::store_v(dst + i, aie::load_v<16>(src + i));
        mem_barrier();
        _lock_release(Y_CONS);
        yi ^= 1;
    };

    for (;;) {
        const uint8_t* hdr = take_w();
        const int32_t* h = reinterpret_cast<const int32_t*>(hdr);
        const int32_t op = h[0];

        if (op == OP_SINK) {
            drop_w();
            AIE_LOOP_NO_UNROLL
            for (int i = 0; i < Y_UNIT; i += 64) aie::store_v(acc_buf + i, aie::zeros<float, 64>());
            emit_y(acc_buf);
        } else if (op == OP_POLL) {
            const int32_t want_reply = h[1];
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            copy_bytes_64(tk_buf, hdr, UNIT);
            mem_barrier();
            drop_w();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            mem_barrier();
            if (want_reply) {
                uint32_t reply[8];
                const uint32_t* tk32 = reinterpret_cast<const uint32_t*>(tk_buf);
                for (int k = 0; k < 8; k++) reply[k] = tk32[k];
                _up_lock_release(TK_PROD);
                _lock_acquire(Y_PROD);
                mem_barrier();
                uint32_t* dst = reinterpret_cast<uint32_t*>(y_ring[yi]);
                for (int k = 0; k < 8; k++) dst[k] = reply[k];
                mem_barrier();
                _lock_release(Y_CONS);
                yi ^= 1;
            } else {
                _up_lock_release(TK_PROD);
            }
        } else if (op == OP_PROJ8_Q40 || op == OP_PROJ8_Q41) {
            const int32_t ng = h[1], ncb = h[2];
            if (op == OP_PROJ8_Q41) {
                copy_bytes_64(reinterpret_cast<uint8_t*>(xs_buf), hdr + 128, 2048);
            }
            drop_w();

            // Load ncb x-units (each 4608 B = x_hi 2304 B | x_lo 2304 B).
            for (int cb = 0; cb < ncb; cb++) {
                const uint8_t* xu = take_w();
                copy_bytes_64(x_buf + cb * UNIT, xu, UNIT);
                drop_w();
            }

            // Stream ng groups of 32 output rows.
            for (int g = 0; g < ng; g++) {
                if (op == OP_PROJ8_Q41) {
                    const uint8_t* mu = take_w();
                    init_q41_mins(acc_buf, mu, reinterpret_cast<const bf16*>(xs_buf), ncb);
                    drop_w();
                } else {
                    AIE_LOOP_NO_UNROLL
                    for (int i = 0; i < Y_UNIT; i += 64) aie::store_v(acc_buf + i, aie::zeros<float, 64>());
                }
                for (int cb = 0; cb < ncb; cb++) {
                    const uint8_t* wu = take_w();
                    accum_q40_block(acc_buf, wu, x_buf + cb * UNIT);
                    drop_w();
                }
                emit_y(acc_buf);
            }
        } else {
            drop_w();
        }
    }
}
