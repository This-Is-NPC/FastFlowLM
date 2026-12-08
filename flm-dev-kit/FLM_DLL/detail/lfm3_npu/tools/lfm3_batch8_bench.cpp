// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Multi-agent B=1..8 parity & throughput benchmark for LFM3-1.7B persistent NPU decode.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "models/lfm3/lfm3_npu.hpp"
#include "npu_utils/npu_utils.hpp"

static float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static int argmax_bf16(const uint16_t* p, int V) {
    int best = 0;
    float bv = -1e30f;
    for (int i = 0; i < V; i++) {
        const float v = bf2f(p[i]);
        if (v > bv) { bv = v; best = i; }
    }
    return best;
}

static double cos_u16(const uint16_t* a, const uint16_t* b, int V) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < V; i++) {
        const double x = bf2f(a[i]), y = bf2f(b[i]);
        ab += x * y; aa += x * x; bb += y * y;
    }
    return ab / (std::sqrt(aa * bb) + 1e-30);
}

int main(int argc, char** argv) {
    const char* home = std::getenv("HOME");
    std::string pkg = std::getenv("FLM_MODEL_PATH") ? std::string(std::getenv("FLM_MODEL_PATH"))
        : (home ? std::string(home) + "/.config/flm/models/LFM3-1.7B-NPU2" : "LFM3-1.7B-NPU2");
    std::string xroot = std::getenv("FLM_XCLBIN_ROOT") ? std::string(std::getenv("FLM_XCLBIN_ROOT"))
        : "../../../../src";
    int max_len = 4096;
    int prompt_len = 512;
    int gen_steps = 64;
    bool parity = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--pkg") pkg = next();
        else if (a == "--xclbin-root") xroot = next();
        else if (a == "--max-length") max_len = std::stoi(next());
        else if (a == "--prompt-len") prompt_len = std::stoi(next());
        else if (a == "--steps") gen_steps = std::stoi(next());
        else if (a == "--no-parity") parity = false;
    }

    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    {
        std::ifstream cf(std::filesystem::path(pkg) / "config.json");
        cfg._json_config = nlohmann::json::parse(cf);
    }
    cfg._json_config["is_vlm"] = false;
    cfg._json_config["is_audio"] = false;

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    const auto t0 = clk::now();
    Q4NX q4nx(pkg);
    flm_rt::device dev(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &dev, false);
    lfm3_npu engine(cfg, &npu, max_len);
    engine.load_weights(q4nx);
    const auto t1 = clk::now();
    std::printf("Loaded LFM3-1.7B in %.2f s\n", ms(t0, t1) / 1000.0);

    const lfm3_batch_api* bapi = lfm3_npu_batch_api(&engine);
    if (!bapi || !bapi->is_ready(&engine)) {
        std::fprintf(stderr, "ERROR: lfm3_batch_api not ready!\n");
        return 1;
    }
    const int V = bapi->vocab_size;

    // 1. Parity test: 8 independent prompts with DIFFERENT lengths & DIFFERENT tokens,
    //    verify B=8 decode matches B=1 standalone decode bit-accurately across 8 steps!
    if (parity) {
        std::vector<std::vector<int>> prompts(8);
        std::vector<std::vector<int>> ref_tokens(8);
        std::vector<std::vector<uint16_t>> ref_last_logits(8, std::vector<uint16_t>(V));
        for (int s = 0; s < 8; s++) {
            const int len = 12 + s * 3;
            prompts[s].resize(len);
            prompts[s][0] = 124894; // BOS
            for (int k = 1; k < len; k++) prompts[s][k] = 500 + s * 137 + k * 7;
        }

        // Run each agent standalone (B=1) in slot 0
        std::vector<uint16_t> logits1(V);
        for (int s = 0; s < 8; s++) {
            bapi->reset_slot(&engine, 0);
            bapi->prefill_slot(&engine, 0, prompts[s].data(), (int)prompts[s].size(), logits1.data());
            int tok = argmax_bf16(logits1.data(), V);
            ref_tokens[s].push_back(tok);
            const int sl0 = 0;
            for (int step = 0; step < 8; step++) {
                bapi->decode_batch(&engine, &sl0, &tok, 1, logits1.data());
                tok = argmax_bf16(logits1.data(), V);
                ref_tokens[s].push_back(tok);
            }
            ref_last_logits[s] = logits1;
        }

        // Now run ALL 8 agents simultaneously (B=8) in slots 0..7
        int slots8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int cur_tok[8];
        std::vector<std::vector<int>> batch_tokens(8);
        for (int s = 0; s < 8; s++) {
            bapi->reset_slot(&engine, s);
            bapi->prefill_slot(&engine, s, prompts[s].data(), (int)prompts[s].size(), logits1.data());
            cur_tok[s] = argmax_bf16(logits1.data(), V);
            batch_tokens[s].push_back(cur_tok[s]);
        }
        std::vector<uint16_t> logits8((size_t)8 * V);
        for (int step = 0; step < 8; step++) {
            bapi->decode_batch(&engine, slots8, cur_tok, 8, logits8.data());
            for (int s = 0; s < 8; s++) {
                cur_tok[s] = argmax_bf16(&logits8[(size_t)s * V], V);
                batch_tokens[s].push_back(cur_tok[s]);
            }
        }
        int exact_slots = 0;
        double min_cos = 1.0;
        for (int s = 0; s < 8; s++) {
            const double c = cos_u16(&logits8[(size_t)s * V], ref_last_logits[s].data(), V);
            min_cos = std::min(min_cos, c);
            const bool eq = (batch_tokens[s] == ref_tokens[s]);
            if (eq) exact_slots++;
            std::printf("  parity slot %d (len=%zu): cos=%.6f greedy_8steps=%s\n",
                        s, prompts[s].size(), c, eq ? "EXACT" : "DIFF");
        }
        std::printf("PARITY SUMMARY: %d/8 slots greedy-exact, min_cos=%.6f\n\n", exact_slots, min_cos);
    }

    // 2. Shared-prefix fork + B = 1, 2, 4, 8 throughput sweep at `prompt_len`
    std::vector<int> shared_prompt(prompt_len);
    shared_prompt[0] = 124894;
    for (int i = 1; i < prompt_len; i++) shared_prompt[i] = 1000 + (i * 31) % 30000;

    std::vector<uint16_t> ltmp(V);
    bapi->reset_slot(&engine, 0);
    const auto tp0 = clk::now();
    bapi->prefill_slot(&engine, 0, shared_prompt.data(), prompt_len, ltmp.data());
    const double prefill_ms = ms(tp0, clk::now());

    const auto tf0 = clk::now();
    for (int s = 1; s < 8; s++) bapi->fork_slot(&engine, 0, s);
    const double fork_ms = ms(tf0, clk::now());
    std::printf("Shared prefix (%d tok): prefill=%.1f ms (%.1f tok/s), fork 7 slots=%.2f ms\n\n",
                prompt_len, prefill_ms, prompt_len * 1000.0 / prefill_ms, fork_ms);

    const int first_tok = argmax_bf16(ltmp.data(), V);
    std::vector<uint16_t> logits_b((size_t)8 * V);

    std::printf("  Batch | Ctx | Step (ms) | Per-Agent (tok/s) | Aggregate (tok/s)\n");
    std::printf("--------------------------------------------------------------------\n");
    for (int B : {1, 2, 4, 8}) {
        // Restore exact prompt_len context for active slots from slot 0 (or re-fork)
        // Use slots 0..B-1 after resetting from a saved base? Easiest: fork slot 7 -> 0..B-1 (except keep slot 7 clean until B=8)
        // Actually run B=1..8 on fresh forked slots from slot 7 (keep slot 7 untouched during B=1,2,4, then run B=8 last!)
        int sl[8], tok[8];
        for (int b = 0; b < B; b++) {
            if (B < 8) bapi->fork_slot(&engine, 7, b);
            sl[b] = b;
            tok[b] = (first_tok + b * 17) % V;
        }
        // 4 warmup steps
        for (int w = 0; w < 4; w++) {
            bapi->decode_batch(&engine, sl, tok, B, logits_b.data());
            for (int b = 0; b < B; b++) tok[b] = argmax_bf16(&logits_b[(size_t)b * V], V);
        }
        const auto td0 = clk::now();
        for (int step = 0; step < gen_steps; step++) {
            bapi->decode_batch(&engine, sl, tok, B, logits_b.data());
            for (int b = 0; b < B; b++) tok[b] = argmax_bf16(&logits_b[(size_t)b * V], V);
        }
        const double dt_ms = ms(td0, clk::now());
        const double step_ms = dt_ms / gen_steps;
        const double per_agent = 1000.0 / step_ms;
        const double agg = per_agent * B;
        std::printf("  B = %d | %4d |   %6.2f  |      %6.2f       |      %7.2f\n",
                    B, prompt_len, step_ms, per_agent, agg);
    }
    bapi->stop_persist(&engine);
    return 0;
}
