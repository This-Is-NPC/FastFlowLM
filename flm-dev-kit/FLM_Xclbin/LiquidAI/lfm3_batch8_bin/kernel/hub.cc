// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Persistent hub core for LFM3-1.7B B=1..8 decode overlay:
//   args[15] == 3 : address capture (reads 48-bit DDR addresses of shim 0 BDs 12..15 -> tk[0..7])
//   args[15] == 4 : persistent phase dispatcher (polls host command block in DDR via core (0,4))

#include "hub_ctrl.hpp"

static constexpr int START = 10, TR_PROD = 11, TR_CONS = 12, TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;
static constexpr uint32_t CTRL_ID[8] = {16, 17, 0, 8, 12, 14, 6, 7}, RESP_ID = 28;
static constexpr uint32_t P_POLL_BD = 6, P_SINK_BD = 7, P_TOK_BD = 10;
static constexpr uint32_t CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
static constexpr uint32_t E_S2MM = 1u << 4, E_TOKEN = 1u << 9;
static constexpr uint32_t K_END = 1, K_END_SINK = 2;

static uint32_t g_cmd[4 * MAX_E];

static void end_sink(uint32_t* out) {
    hub_ctrl::shim_push_s2mm_token(out, CTRL_ID[0], 0, P_TOK_BD);
    hub_ctrl::shim_push(out, CTRL_ID[0], 0, P_SINK_BD);
}

static void capture(uint32_t* out, uint32_t* in, uint32_t* tk) {
    uint32_t a[8];
    for (uint32_t k = 0; k < 8; k++)
        a[k] = hub_ctrl::shim_read(out, in, CTRL_ID[0], RESP_ID, hub_ctrl::bd_addr(12 + k / 2) + 4 + 4 * (k & 1));
    _lock_acquire(TK_CONS);
    __builtin_aie2p_sched_barrier();
    for (int k = 0; k < 8; k++) tk[k] = a[k];
    __builtin_aie2p_sched_barrier();
    _lock_release(TK_DONE);
}

static void persist(uint32_t* out, const int32_t* args, uint32_t* tk) {
    const uint32_t idle_max = (uint32_t)args[6];
    volatile uint32_t* t = (volatile uint32_t*)tk;
    uint32_t last = 0, idle = 0;
    for (;;) {
        hub_ctrl::shim_push(out, CTRL_ID[0], 1, P_POLL_BD);
        _lock_acquire(TK_CONS);
        __builtin_aie2p_sched_barrier();
        const uint32_t s = t[CMD_SEQ], n = t[CMD_N], kind = t[CMD_KIND];
        const bool fresh = s != last && s == t[CMD_SEQ_END] && n <= MAX_E;
        if (fresh) {
            for (uint32_t i = 0; i < 4 * n; i++) g_cmd[i] = t[CMD_E + i];
        }
        __builtin_aie2p_sched_barrier();
        _lock_release(TK_DONE);
        if (!fresh) {
            if (++idle >= idle_max) { end_sink(out); return; }
            continue;
        }
        idle = 0;
        last = s;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t ctl = g_cmd[4 * i], words = g_cmd[4 * i + 1];
            const uint32_t col = ctl & 7, ch = (ctl >> 3) & 1, bd = (ctl >> 5) & 15;
            hub_ctrl::shim_bd(out, CTRL_ID[col], bd, g_cmd[4 * i + 2], g_cmd[4 * i + 3], 0, words, 0);
            if (ctl & E_S2MM)
                hub_ctrl::shim_push_s2mm(out, CTRL_ID[col], ch, bd | ((ctl & E_TOKEN) ? (15u << 8 | 1u << 31) : 0u));
            else
                hub_ctrl::shim_push(out, CTRL_ID[col], ch, bd);
        }
        if (kind & K_END) return;
        if (kind & K_END_SINK) { end_sink(out); return; }
    }
}

extern "C" void hub(uint32_t* out, uint32_t* in, int32_t* args, uint32_t* tr, uint8_t* tk) {
    (void)tr;
    _lock_acquire(START);
    if (args[15] == 3) { capture(out, in, reinterpret_cast<uint32_t*>(tk)); return; }
    if (args[15] == 4) { persist(out, args, reinterpret_cast<uint32_t*>(tk)); return; }
}
