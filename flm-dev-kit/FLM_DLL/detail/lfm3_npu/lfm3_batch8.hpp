// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file lfm3_batch8.hpp
/// \brief Persistent B=1..8 NPU decode engine for LFM3-1.7B (lfm3_batch8_bin/batch8.xclbin)
///        with multi-slot state pool, 256-slot SWA ring buffers, and optional INT8 full-attn KV cache.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "lfm3_model_def.hpp"

struct lfm3_batch8_ctx {
    static constexpr int MAX_BATCH = 8;
    static constexpr int CH = 16;
    static constexpr int UNIT = 4608;
    static constexpr int Y_UNIT = 256;          // floats per 32-row x 8-token y unit
    static constexpr size_t Y_BYTES = Y_UNIT * sizeof(float);

    struct slot_state {
        int ctx = 0;
        // 13 conv layers x (K-1) x D bf16, stored as cyclic ring (slot = pos % (K-1))
        std::vector<uint16_t> conv_ring;
        // 5 SWA layers: fixed 256-slot ring, [swa_idx][2 (K,V)][nkv 4][256][DH 128] bf16 (~2.5 MB/slot)
        std::vector<uint16_t> swa_kv;
        // 6 Full-Attn layers: either BF16 ([full_idx][2][nkv 4][MAX_L][DH 128]) or INT8 + fp32 scales
        std::vector<uint16_t> full_kv_bf16;
        std::vector<int8_t> full_kv_i8;
        std::vector<float> full_kv_scale;
    };

    const lfm3_desc* desc = nullptr;
    uint32_t MAX_L = 4096;
    bool kv_int8 = false;
    bool ready = false;
    bool profile = false;

    // Layer index maps into compact per-kind arrays
    int num_conv = 0, num_swa = 0, num_full = 0;
    std::vector<int> conv_slot_idx;   // layer -> 0..12 or -1
    std::vector<int> swa_slot_idx;    // layer -> 0..4  or -1
    std::vector<int> full_slot_idx;   // layer -> 0..5  or -1

    // Multi-slot state pool
    std::vector<slot_state> slots;

    // NPU resources (opaque implementation details in lfm3_batch8.cpp)
    struct NpuState;
    std::unique_ptr<NpuState> ns;

    static bool is_supported(const lfm3_desc& d);

    lfm3_batch8_ctx(npu_xclbin_manager* npu, const std::string& xclbin_path,
                    const lfm3_desc& d, uint32_t max_len, bool use_int8_kv);
    ~lfm3_batch8_ctx();

    /// Pack all 24 layers (zero-mins Q4_0, 4608 B/block) + lm_head (Q4_1 mins + Q4_0) into device BOs
    /// and capture their 48-bit device addresses.
    void build_weights(const std::vector<lfm3_layer_weights>& layers,
                       const lfm3_cpu::qmat& lm_head,
                       const buffer<bf16>& final_norm);

    void reset_slot(int s);
    void fork_slot(int src, int dst);
    void update_max_length(uint32_t new_max_l);

    /// Sync slot `slot` from/to lfm3_npu::Impl's linear kv_cache + conv_hist (used after prefill or state restore).
    void import_slot(int slot, int ctx_len,
                     const std::vector<buffer<bf16>>& conv_hist,
                     const std::vector<int>& conv_index,
                     const std::vector<buffer<bf16>>& kv_cache,
                     uint32_t src_max_l);
    void export_slot(int slot,
                     std::vector<buffer<bf16>>& conv_hist,
                     const std::vector<int>& conv_index,
                     std::vector<buffer<bf16>>& kv_cache,
                     uint32_t dst_max_l) const;

    /// Run one decode step for B (1..8) active slots simultaneously on the persistent NPU overlay.
    /// `out_logits` has stride `desc->vocab_size` uint16_t per batch item (bf16).
    void decode_batch(const int* slot_ids, const int* token_ids, int B,
                      const std::vector<lfm3_layer_weights>& layers,
                      const Embedding& embedding,
                      const buffer<bf16>& final_norm,
                      uint16_t* out_logits);

    /// Gracefully stop the persistent NPU hub before running prefill or other xclbins!
    void stop_persist();
};
