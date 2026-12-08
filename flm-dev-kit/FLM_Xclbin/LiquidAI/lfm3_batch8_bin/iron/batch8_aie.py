# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# LFM3-1.7B persistent B=1..8 decode overlay:
#   - 16 stream cores (rows 3 and 4 across all 8 columns) fed 1-to-1 by all 16 shim DMA channels.
#   - Uniform UNIT = 4608 B (zero-mins Q4_0 weight block = 512 B scales + 4096 B int4 nibbles,
#     OR one 256-col x_hi + x_lo bfp16ebs8 tile pair = 2304 + 2304 B, OR one Q4_1 mins block).
#   - Hub core at (0, 5) drives all 16 shim channels persistently via DDR command polling (~3-5 us/phase)
#     and supports 48-bit BO address capture for both XRT and HRX.

import inspect
import os
import numpy as np

from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
try:
    from aie.helpers.dialects.ext.scf import _for as range_
except ImportError:
    from aie.helpers.dialects.scf import _for as range_

from utils import connect_dma, core_link_kwargs, dma_bd_compat, generate_tile_map, lock_acquire, lock_release, NEW_LINK_API

COLS = 8
STREAM_ROWS = 2
UNIT = 4608          # bytes: 512 B scales + 4096 B int4 qs (or 32x72 x_hi + 32x72 x_lo)
RING = 3             # triple-buffered weight/header ring per stream core (13,824 B)
Y_UNIT = 256         # floats: 4 row-tiles x 8 tokens x 8 rows = 32 rows x 8 tokens (1024 B)
X_BYTES = 8 * UNIT   # bytes: up to 8 column blocks (K <= 2048) of [x_hi | x_lo] (36,864 B)
XS_ELEMS = 1024      # bf16: [512 hi | 512 lo] per-group x sums for Q4_1 lm_head (2,048 B)
STACK = 4096         # bytes
TK = UNIT // 4       # 1152 uint32 words shared between core (0, 4) and hub (0, 5)

HUB_COL, HUB_ROW = 0, 3     # CT[3][0] = tile (0, 5)
HUB_OUT, HUB_IN, HUB_ARGS, HUB_TR = 0x8000, 0x8100, 0x8200, 0x8300
HUB_STACK = 4096
CTRL_IDS = [int(v) for v in os.environ.get("DEC_CTRL_IDS", "16,17,0,8,12,14,6,7").split(",")]
RESP_ID = int(os.environ.get("DEC_RESP_ID", "28"))


def stream_core(ct, unit_ty, y_ty, x_ty, xs_ty, acc_ty, fn, tk, ch_id):
    w = [aie.buffer(ct.tile, unit_ty, name=f"w{i}_{ct.row}_{ct.col}") for i in range(RING)]
    y = [aie.buffer(ct.tile, y_ty, name=f"y{i}_{ct.row}_{ct.col}") for i in range(2)]
    x = aie.buffer(ct.tile, x_ty, name=f"x_{ct.row}_{ct.col}")
    xs = aie.buffer(ct.tile, xs_ty, name=f"xs_{ct.row}_{ct.col}")
    acc = aie.buffer(ct.tile, acc_ty, name=f"acc_{ct.row}_{ct.col}")
    w_prod = aie.lock(ct.tile, lock_id=0, init=RING)
    w_cons = aie.lock(ct.tile, lock_id=1, init=0)
    y_prod = aie.lock(ct.tile, lock_id=2, init=2)
    y_cons = aie.lock(ct.tile, lock_id=3, init=0)

    @aie.core(ct.tile, stack_size=STACK, **core_link_kwargs("batch8_core.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            fn(*w, *y, x, xs, acc, w[0] if tk is None else tk, ch_id)

    @aie.mem(ct.tile)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[1], chain=block[1 + RING])
        for i in range(RING):
            with block[1 + i]:
                lock_acquire(w_prod, 1)
                dma_bd_compat(w[i])
                lock_release(w_cons, 1)
                aie.next_bd(block[1 + (i + 1) % RING])
        with block[1 + RING]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[2 + RING], chain=block[4 + RING])
        for i in range(2):
            with block[2 + RING + i]:
                lock_acquire(y_cons, 1)
                dma_bd_compat(y[i])
                lock_release(y_prod, 1)
                aie.next_bd(block[2 + RING + (i + 1) % 2])
        with block[4 + RING]:
            aie.EndOp()


def hub_core(ct):
    u32 = np.dtype[np.uint32]
    out = aie.buffer(ct.tile, np.ndarray[(8,), u32], name="hub_out", address=HUB_OUT)
    inp = aie.buffer(ct.tile, np.ndarray[(4,), u32], name="hub_in", address=HUB_IN)
    args = aie.buffer(ct.tile, np.ndarray[(16,), np.dtype[np.int32]], name="hub_args", address=HUB_ARGS)
    out_prod = aie.lock(ct.tile, lock_id=6, init=1)
    out_cons = aie.lock(ct.tile, lock_id=7, init=0)
    in_prod = aie.lock(ct.tile, lock_id=8, init=1)
    in_cons = aie.lock(ct.tile, lock_id=9, init=0)
    aie.lock(ct.tile, lock_id=10, init=0)   # START
    tr = aie.buffer(ct.tile, np.ndarray[(4,), u32], name="hub_tr", address=HUB_TR)
    tr_prod = aie.lock(ct.tile, lock_id=11, init=1)
    tr_cons = aie.lock(ct.tile, lock_id=12, init=0)
    tk = aie.buffer(ct.tile, np.ndarray[(UNIT,), np.dtype[np.uint8]], name="hub_tk")
    aie.lock(ct.tile, lock_id=13, init=1)   # TK_PROD
    aie.lock(ct.tile, lock_id=14, init=0)   # TK_CONS
    aie.lock(ct.tile, lock_id=15, init=0)   # TK_DONE
    ty = [np.ndarray[(8,), u32], np.ndarray[(4,), u32], np.ndarray[(16,), np.dtype[np.int32]],
          np.ndarray[(4,), u32], np.ndarray[(UNIT,), np.dtype[np.uint8]]]
    fn = aie.external_func("hub", ty, link_with="hub.o") if NEW_LINK_API else aie.external_func("hub", ty)

    @aie.core(ct.tile, stack_size=HUB_STACK, **core_link_kwargs("hub.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            fn(out, inp, args, tr, tk)

    @aie.mem(ct.tile)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[1], chain=block[2])
        with block[1]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(inp, offset=0, len=1, bd_id=11)
            lock_release(in_cons, 1)
            aie.next_bd(block[1])
        with block[2]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[3], chain=block[4])
        with block[3]:
            lock_acquire(out_cons, 1)
            aie.dma_bd(out, offset=0, len=1, bd_id=10)
            lock_release(out_prod, 1)
            aie.next_bd(block[3])
        with block[4]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[5], chain=block[6])
        with block[5]:
            lock_acquire(tr_cons, 1)
            aie.dma_bd(tr, offset=0, len=1)
            lock_release(tr_prod, 1)
            aie.next_bd(block[5])
        with block[6]:
            aie.EndOp()
    return tk


def design():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, COLS)
            unit_ty = np.ndarray[(UNIT,), np.dtype[np.uint8]]
            y_ty = np.ndarray[(Y_UNIT,), np.dtype[np.float32]]
            x_ty = np.ndarray[(X_BYTES,), np.dtype[np.uint8]]
            xs_ty = np.ndarray[(XS_ELEMS,), np.dtype[np.uint16]]
            acc_ty = np.ndarray[(Y_UNIT,), np.dtype[np.float32]]
            args = [unit_ty] * RING + [y_ty] * 2 + [x_ty, xs_ty, acc_ty, unit_ty, T.i32()]
            fn = aie.external_func("batch8_core", args, link_with="batch8_core.o") if NEW_LINK_API else aie.external_func("batch8_core", args)

            hub = CT[HUB_ROW][HUB_COL]
            hub_tk = hub_core(hub)
            for j in range(COLS):
                for r in range(STREAM_ROWS):
                    tk = hub_tk if (j == HUB_COL and r == 1) else None
                    st = CT[1 + r][j]
                    stream_core(st, unit_ty, y_ty, x_ty, xs_ty, acc_ty, fn, tk, j + COLS * r)
                    connect_dma(IT[j], st, r, 1)
                    connect_dma(st, IT[j], 0, r)

            _pf_uses_dests = "dests" in inspect.signature(aie.packetflow.__init__).parameters
            def _packetflow(pkt_id, source, source_port, source_channel, dest, dest_port, dest_channel):
                if _pf_uses_dests:
                    return aie.packetflow(pkt_id=pkt_id, source=source, source_port=source_port, source_channel=source_channel,
                                          dests={"dest": dest, "port": dest_port, "channel": dest_channel})
                return aie.packetflow(pkt_id=pkt_id, source=source, source_port=source_port, source_channel=source_channel,
                                      dest=dest, dest_port=dest_port, dest_channel=dest_channel)

            for j in range(COLS):
                _packetflow(CTRL_IDS[j], hub.tile, aie.WireBundle.DMA, 1, IT[j].tile, aie.WireBundle.TileControl, 0)
            _packetflow(RESP_ID, IT[0].tile, aie.WireBundle.TileControl, 0, hub.tile, aie.WireBundle.DMA, 1)
        print(ctx.module)


if __name__ == "__main__":
    try:
        design()
    except AttributeError as e:
        if "_clear_live_operations" not in str(e):
            raise
