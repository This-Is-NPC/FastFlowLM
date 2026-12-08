/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file lfm3_batch_scheduler.hpp
 * \brief Continuous-batching scheduler for LFM3 persistent B=1..8 NPU decode in flm serve.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "AutoModel/model_request_error.hpp"
#include "AutoModel/modeling_lfm3.hpp"
#include "chat/chat_format.hpp"
#include "chat/chat_parser.hpp"
#include "chat/chat_stream.hpp"
#include "chat/message_roles.hpp"
#include "chat_core.hpp"
#include "http_server.hpp"
#include "models/lfm3/flm/aie2p/lfm3_npu.hpp"
#include "modules/sampler.hpp"
#include "protocol_openai_chat.hpp"
#include "tokenizer/tokenizer.hpp"
#include "utils/utils.hpp"
#include "wstream_buf.hpp"

class Lfm3BatchScheduler {
public:
    struct LeaseHooks {
        std::function<bool(const std::atomic<bool>& abort_flag)> acquire_exclusive;
        std::function<void()> release_exclusive;
    };

    struct Job {
        std::shared_ptr<void> model_keepalive; // pins owning ChatModel until job completes
        LFM3* model = nullptr;
        const lfm3_batch_api* api = nullptr;
        void* eng = nullptr;
        std::string reply_model;
        json raw_messages;
        json tools;
        bool stream = false;
        bool include_usage = false;
        bool ignore_eos = false;
        bool continue_final = false;
        bool parse_tool_calls = false;
        std::optional<bool> explicit_think;
        std::optional<std::string> resolved_effort;
        int max_tokens = 2048;
        int min_tokens = 0;
        std::optional<float> temperature;
        std::optional<int> top_k;
        std::optional<float> top_p;
        std::optional<float> min_p;
        std::optional<float> rep_penalty;
        std::optional<float> freq_penalty;
        std::optional<float> pre_penalty;
        std::optional<int> repeat_last_n;
        std::optional<uint64_t> seed;
        std::function<json(json, std::string&)> normalize_for_template;
        std::function<void()> on_burst_invalidate;
        std::function<void(const json&)> send_response;
        std::function<void(const json&, bool)> send_streaming_response;
        std::shared_ptr<CancellationToken> cancel;
        std::function<void()> on_done;
    };

    Lfm3BatchScheduler() {
        if (const char* s = std::getenv("LFM3_BATCH_COALESCE_MS")) {
            int v = std::atoi(s);
            if (v >= 0 && v <= 50) coalesce_ms_ = v;
        }
        worker_ = std::thread([this] { run_loop(); });
    }

    ~Lfm3BatchScheduler() {
        stop();
    }

    Lfm3BatchScheduler(const Lfm3BatchScheduler&) = delete;
    Lfm3BatchScheduler& operator=(const Lfm3BatchScheduler&) = delete;

    void set_lease_hooks(LeaseHooks hooks) {
        std::lock_guard<std::mutex> lock(mu_);
        hooks_ = std::move(hooks);
    }

    bool enqueue(std::unique_ptr<Job> job) {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_ || evicting_count_ > 0) return false;
        pending_.push_back(std::move(job));
        cv_.notify_one();
        return true;
    }

    /// Deadlock-free eviction helper called while holding Target::exclusive (e.g., RestHandler::evict_chat).
    /// Interrupts any blocked acquire_exclusive wait, rejects pending jobs targeting `doomed_eng`, and
    /// waits only if the worker is still executing on `doomed_eng`.
    void evict_engine(void* doomed_eng) {
        std::vector<std::unique_ptr<Job>> rejected;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (stopping_) return;
            ++evicting_count_;
            abort_acquire_.store(true);
            for (auto it = pending_.begin(); it != pending_.end();) {
                if (*it && (*it)->eng == doomed_eng) {
                    rejected.push_back(std::move(*it));
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            cv_.notify_all();
            idle_cv_.wait(lock, [this, doomed_eng] {
                return stopping_.load() || (!acquiring_ && active_eng_ != doomed_eng);
            });
            --evicting_count_;
            if (evicting_count_ == 0 && !stopping_.load()) {
                abort_acquire_.store(false);
            }
            cv_.notify_all();
        }
        for (auto& j : rejected) {
            reject_job(j, 503, "service_unavailable_error", "Model is being unloaded; please retry.");
        }
    }

    /// Stop accepting jobs, cancel any in-flight jobs, and join the worker thread.
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) return;
            stopping_.store(true);
            abort_acquire_.store(true);
            for (auto& j : pending_) {
                if (j && j->cancel) j->cancel->cancel();
            }
            for (auto& c : active_cancels_) {
                if (c) c->cancel();
            }
        }
        cv_.notify_all();
        idle_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lock(mu_);
        stopped_ = true;
    }

private:
    using clk = std::chrono::steady_clock;

    struct ActiveSlot {
        int slot_id = -1;
        std::unique_ptr<Job> job;
        std::vector<int> prompt_tokens;
        std::string prompt_tail;
        std::unique_ptr<openai_chat_sink> sink;
        std::unique_ptr<chat_turn_ostream> ostream;
        chat_parse_options parse_options{};
        std::string output_prefill;
        std::string raw_text;
        Sampler sampler;
        int next_token = -1;
        int generated_tokens = 0;
        int cached_prompt_tokens = 0;
        uint64_t prefill_ns = 0;
        clk::time_point decode_start{};
        bool decode_started = false;
        bool done_called = false;

        void notify_done() {
            if (!done_called) {
                done_called = true;
                if (job && job->on_done) {
                    auto cb = std::move(job->on_done);
                    cb();
                }
            }
        }
    };

    static void close_session_after_reply(const std::shared_ptr<CancellationToken>& cancel) {
        if (const auto s = cancel ? cancel->session.lock() : nullptr) {
            s->close_after_reply();
        }
    }

    static void reject_job(std::unique_ptr<Job>& j, int status, const std::string& type, const std::string& msg) {
        if (!j) return;
        try {
            close_session_after_reply(j->cancel);
            openai_chat_sink sink(j->send_response, j->send_streaming_response, j->include_usage);
            sink.on_error({status, type, msg, "", std::nullopt});
        } catch (...) {}
        if (j->on_done) {
            auto cb = std::move(j->on_done);
            cb();
        }
    }

    static inline void bf16_to_f32(float* dst, const uint16_t* src, int n) {
        for (int i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&dst[i], &u, sizeof(float));
        }
    }

    static int sample_from_bf16(ActiveSlot& a, const uint16_t* bf_logits, int vocab,
                                std::vector<float>& f32_buf) {
        if ((int)f32_buf.size() < vocab) f32_buf.resize(vocab);
        bf16_to_f32(f32_buf.data(), bf_logits, vocab);
        if (a.job->ignore_eos || a.generated_tokens < a.job->min_tokens) {
            for (int eos_id : a.job->model->eos_ids()) {
                if (eos_id >= 0 && eos_id < vocab) {
                    f32_buf[eos_id] = -std::numeric_limits<float>::infinity();
                }
            }
        }
        return a.sampler.sample(f32_buf.data());
    }

    static void emit_token_text(ActiveSlot& a, int tok) {
        if (!a.job->model->is_normal_token_id(tok)) return;
        std::string piece = a.job->model->decode_token_text(tok);
        if (a.job->stream) {
            (*a.ostream) << piece << std::flush;
        } else {
            a.raw_text += piece;
        }
    }

    static void finish_slot(ActiveSlot& a, chat_finish finish, bool generated, int ctx_tokens) {
        const uint64_t decode_ns = a.decode_started
            ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - a.decode_start).count())
            : 1;
        const uint64_t prefill_ns = std::max<uint64_t>(1, a.prefill_ns);

        const chat_msg* msg_ptr = nullptr;
        chat_msg local_msg;
        std::unique_ptr<chat_stream> nonstream_parser;
        try {
            if (a.job->stream && a.ostream) {
                msg_ptr = &a.ostream->finish();
            } else if (generated) {
                nonstream_parser = std::make_unique<chat_stream>(
                    a.job->model->get_chat_format(), a.output_prefill, a.parse_options);
                nonstream_parser->update(sanitize_utf8(a.raw_text), true);
                msg_ptr = &nonstream_parser->message();
            } else {
                msg_ptr = &local_msg;
            }
        } catch (...) {
            msg_ptr = &local_msg;
            finish = chat_finish::FAILED;
        }

        if (finish == chat_finish::FAILED) {
            close_session_after_reply(a.job->cancel);
        }
        if (finish == chat_finish::STOP && msg_ptr && !msg_ptr->tool_calls.empty()) {
            finish = chat_finish::TOOL_CALLS;
        }

        chat_turn_end end;
        end.finish = finish;
        end.generated = generated;
        end.message = msg_ptr;
        end.prompt_tokens = static_cast<int>(a.prompt_tokens.size());
        end.cached_prompt_tokens = a.cached_prompt_tokens;
        end.generated_tokens = a.generated_tokens;
        end.load_duration = 0;
        end.prefill_duration = prefill_ns;
        end.decoding_duration = std::max<uint64_t>(1, decode_ns);
        end.context_tokens = std::max(0, ctx_tokens);
        end.context_capacity = static_cast<unsigned int>(a.job->model->max_context_length());
        end.prefix_cache = nullptr;

        try {
            a.sink->on_end(end);
        } catch (const std::exception& e) {
            header_print("WARNING", std::string("LFM3 batch on_end exception: ") + e.what());
        } catch (...) {}

        const double prefill_s = static_cast<double>(prefill_ns) / 1e9;
        const double decode_s = static_cast<double>(std::max<uint64_t>(1, decode_ns)) / 1e9;
        const int new_prompt = std::max(0, end.prompt_tokens - end.cached_prompt_tokens);
        std::ostringstream os;
        os << std::fixed << std::setprecision(3)
           << "Batch request done [slot " << a.slot_id << "]: prompt " << end.prompt_tokens << " tokens";
        if (end.cached_prompt_tokens > 0) os << " (" << end.cached_prompt_tokens << " forked)";
        os << " (prefill " << prefill_s << " s" << std::setprecision(2);
        if (prefill_s > 0) os << ", " << new_prompt / prefill_s << " tok/s";
        os << "), generated " << end.generated_tokens << " tokens (decode "
           << std::setprecision(3) << decode_s << " s" << std::setprecision(2);
        if (decode_s > 0) os << ", " << end.generated_tokens / decode_s << " tok/s";
        os << "), kv " << end.context_tokens << "/" << end.context_capacity;
        header_print("FLM", os.str());

        a.notify_done();
    }

    static void fail_slot(ActiveSlot& a, int status, const std::string& type, const std::string& msg) {
        try {
            close_session_after_reply(a.job->cancel);
            if (a.sink) a.sink->on_error({status, type, msg, "", std::nullopt});
        } catch (...) {}
        a.notify_done();
    }

    static int alloc_free_slot(std::vector<bool>& slot_used, int max_batch) {
        for (int s = 0; s < max_batch; ++s) {
            if (!slot_used[s]) {
                slot_used[s] = true;
                return s;
            }
        }
        return -1;
    }

    static size_t common_prefix_len(const std::vector<int>& a, const std::vector<int>& b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    void update_active_cancels(const std::vector<std::unique_ptr<ActiveSlot>>& active) {
        std::lock_guard<std::mutex> lock(mu_);
        active_cancels_.clear();
        for (const auto& a : active) {
            if (a && a->job && a->job->cancel) active_cancels_.push_back(a->job->cancel);
        }
    }

    sampler_config build_sampler_config(const Job& j, int slot_id) {
        sampler_config sc = j.model->default_sampler_config();
        if (j.temperature) sc.temperature = *j.temperature;
        if (j.top_k) sc.top_k = *j.top_k;
        if (j.top_p) sc.top_p = *j.top_p;
        if (j.min_p) sc.min_p = *j.min_p;
        if (j.rep_penalty) sc.rep_penalty = *j.rep_penalty;
        if (j.freq_penalty) sc.freq_penalty = *j.freq_penalty;
        if (j.pre_penalty) sc.pre_penalty = *j.pre_penalty;
        if (j.seed) {
            sc.has_rng_seed = true;
            sc.rng_seed = *j.seed;
        } else {
            // Mix monotonic counter + slot_id so concurrent unseeded requests never share a coarse clock seed.
            const uint64_t t = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
            const uint64_t seq = seed_counter_.fetch_add(1, std::memory_order_relaxed);
            sc.has_rng_seed = true;
            sc.rng_seed = t ^ (seq * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(slot_id + 1) << 32);
        }
        return sc;
    }

    void admit_new_jobs(std::vector<std::unique_ptr<Job>>& incoming,
                        std::vector<std::unique_ptr<ActiveSlot>>& active,
                        std::vector<bool>& slot_used,
                        std::vector<uint16_t>& bf_logits,
                        std::vector<float>& f32_logits) {
        if (incoming.empty()) return;

        // Normalize messages, render prompt & tokenize on worker_ (under exclusive lease: zero data races!).
        std::vector<std::unique_ptr<ActiveSlot>> batch;
        batch.reserve(incoming.size());
        for (auto& job : incoming) {
            auto a = std::make_unique<ActiveSlot>();
            a->job = std::move(job);
            if (stopping_.load() || (a->job->cancel && a->job->cancel->cancelled())) {
                a->notify_done();
                continue;
            }
            a->sink = std::make_unique<openai_chat_sink>(
                a->job->send_response, a->job->send_streaming_response, a->job->include_usage);

            bool think_on = a->job->model->default_thinking_enabled();
            if (a->job->explicit_think.has_value()) think_on = *a->job->explicit_think;
            if (a->job->resolved_effort.has_value()) think_on = (*a->job->resolved_effort != "none");

            try {
                json msgs = flm::chat::normalize_messages(a->job->raw_messages, a->job->model->message_roles(), nullptr);
                if (a->job->normalize_for_template) {
                    std::string norm_err;
                    msgs = a->job->normalize_for_template(std::move(msgs), norm_err);
                    if (!norm_err.empty()) {
                        fail_slot(*a, 400, "invalid_request_error", norm_err);
                        continue;
                    }
                }
                if (msgs.empty()) {
                    fail_slot(*a, 400, "invalid_request_error", "'messages' must contain at least one non-empty message");
                    continue;
                }
                auto rendered = a->job->model->prepare_batch_prompt(
                    msgs, a->job->tools, think_on, a->job->continue_final);
                if (rendered.tokens.empty()) {
                    fail_slot(*a, 400, "invalid_request_error", "Rendered prompt is empty");
                    continue;
                }
                if (static_cast<int>(rendered.tokens.size()) + 1 >= a->job->model->max_context_length()) {
                    fail_slot(*a, 400, "invalid_request_error",
                              "Prompt exceeds context length (" + std::to_string(rendered.tokens.size()) + "/" +
                              std::to_string(a->job->model->max_context_length()) + ")");
                    continue;
                }
                a->prompt_tokens = std::move(rendered.tokens);
                a->prompt_tail = std::move(rendered.prompt_tail);
            } catch (const ModelRequestError& e) {
                fail_slot(*a, e.http_code(), e.type(), e.what());
                continue;
            } catch (const flm::chat::message_error& e) {
                fail_slot(*a, 400, "invalid_request_error", e.what());
                continue;
            } catch (const std::exception& e) {
                fail_slot(*a, 500, "server_error", std::string("Prompt preparation failed: ") + e.what());
                continue;
            } catch (...) {
                fail_slot(*a, 500, "server_error", "Unknown prompt preparation error");
                continue;
            }

            const int slot_id = alloc_free_slot(slot_used, static_cast<int>(slot_used.size()));
            if (slot_id < 0) {
                fail_slot(*a, 503, "server_error", "No free batch slot");
                continue;
            }
            a->slot_id = slot_id;
            a->parse_options.tools = &a->job->tools;
            a->parse_options.parse_tool_calls = a->job->parse_tool_calls;
            a->parse_options.keep_whitespace = a->job->continue_final;
            a->parse_options.reasoning_may_close = a->job->continue_final && think_on;
            a->output_prefill = chat_format_prefill(
                a->job->model->get_chat_format(), a->prompt_tail,
                a->job->continue_final, a->parse_options.parse_tool_calls);

            sampler_config sc = build_sampler_config(*a->job, slot_id);
            a->sampler = Sampler(a->job->api->vocab_size, sc);
            if (a->job->repeat_last_n.has_value()) {
                const int rln = *a->job->repeat_last_n;
                a->sampler.set_repeat_last_n(rln < 0 ? std::numeric_limits<size_t>::max() : static_cast<size_t>(rln));
            }
            a->sink->on_begin({a->job->reply_model, a->job->stream});
            if (a->job->stream) {
                a->ostream = std::make_unique<chat_turn_ostream>(
                    a->job->model->get_chat_format(), a->parse_options, *a->sink);
            }
            batch.push_back(std::move(a));
        }
        incoming.clear();
        if (batch.empty() || stopping_.load()) {
            for (auto& a : batch) {
                finish_slot(*a, chat_finish::CANCEL, false, 0);
                slot_used[a->slot_id] = false;
            }
            return;
        }

        // Choose optimal shared-prefix group (anchor, shared_len, members) maximizing saved prefill tokens.
        constexpr size_t MIN_SHARED_PREFIX = 64;
        int best_anchor = -1;
        size_t best_shared_len = 0;
        size_t best_saved = 0;
        std::vector<bool> best_members(batch.size(), false);

        if (batch.size() >= 2) {
            for (size_t i = 0; i < batch.size(); ++i) {
                if (batch[i]->job->cancel && batch[i]->job->cancel->cancelled()) continue;
                const auto& pi = batch[i]->prompt_tokens;
                void* eng_i = batch[i]->job->eng;
                std::vector<std::pair<size_t, size_t>> lcps; // (lcp, idx)
                for (size_t j = 0; j < batch.size(); ++j) {
                    if (j == i || batch[j]->job->eng != eng_i) continue;
                    if (batch[j]->job->cancel && batch[j]->job->cancel->cancelled()) continue;
                    size_t lcp = common_prefix_len(pi, batch[j]->prompt_tokens);
                    const size_t cap = std::min(pi.size(), batch[j]->prompt_tokens.size());
                    if (cap > 0) lcp = std::min(lcp, cap - 1);
                    if (lcp >= MIN_SHARED_PREFIX) lcps.push_back({lcp, j});
                }
                if (lcps.empty()) continue;
                // Sort descending by LCP so prefix subsets maximize len * count.
                std::sort(lcps.begin(), lcps.end(), [](auto a, auto b) { return a.first > b.first; });
                for (size_t k = 0; k < lcps.size(); ++k) {
                    const size_t cand_len = lcps[k].first;
                    const size_t saved = cand_len * (k + 1);
                    if (saved > best_saved) {
                        best_saved = saved;
                        best_anchor = static_cast<int>(i);
                        best_shared_len = cand_len;
                        best_members.assign(batch.size(), false);
                        best_members[i] = true;
                        for (size_t m = 0; m <= k; ++m) best_members[lcps[m].second] = true;
                    }
                }
            }
        }

        uint64_t shared_prefill_ns = 0;
        if (best_anchor >= 0 && best_shared_len >= MIN_SHARED_PREFIX && !stopping_.load()) {
            auto& anchor = *batch[best_anchor];
            const auto t0 = clk::now();
            int rc = -1;
            try {
                if (anchor.job->api->reset_slot(anchor.job->eng, anchor.slot_id) == 0) {
                    rc = anchor.job->api->prefill_slot(
                        anchor.job->eng, anchor.slot_id,
                        anchor.prompt_tokens.data(), static_cast<int>(best_shared_len), nullptr);
                }
            } catch (...) {
                rc = -1;
            }
            shared_prefill_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
            if (rc < 0) {
                best_anchor = -1;
                best_shared_len = 0;
                std::fill(best_members.begin(), best_members.end(), false);
            } else {
                int forked_n = 0;
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (static_cast<int>(i) == best_anchor || !best_members[i]) continue;
                    if (stopping_.load() || (batch[i]->job->cancel && batch[i]->job->cancel->cancelled())) {
                        best_members[i] = false;
                        continue;
                    }
                    int frc = -1;
                    try {
                        frc = batch[i]->job->api->fork_slot(anchor.job->eng, anchor.slot_id, batch[i]->slot_id);
                    } catch (...) {
                        frc = -1;
                    }
                    if (frc == 0) {
                        batch[i]->cached_prompt_tokens = static_cast<int>(best_shared_len);
                        ++forked_n;
                    } else {
                        best_members[i] = false;
                    }
                }
                header_print("FLM", "Batch shared-prefix fork: " + std::to_string(best_shared_len) +
                             " tokens prefilled once -> forked to " + std::to_string(forked_n) + " slots (" +
                             std::to_string(static_cast<double>(shared_prefill_ns) / 1e6).substr(0, 6) + " ms)");
            }
        }

        // Prefill each slot (suffix-only for forked slots, full prompt otherwise), sample token 0.
        for (size_t i = 0; i < batch.size(); ++i) {
            auto& a = *batch[i];
            if (stopping_.load() || (a.job->cancel && a.job->cancel->cancelled())) {
                finish_slot(a, chat_finish::CANCEL, false, 0);
                slot_used[a.slot_id] = false;
                continue;
            }
            const int vocab = a.job->api->vocab_size;
            if ((int)bf_logits.size() < vocab) bf_logits.resize(vocab);

            const auto t0 = clk::now();
            const int* ids_ptr = a.prompt_tokens.data();
            int ids_len = static_cast<int>(a.prompt_tokens.size());
            if (best_members[i] && best_shared_len > 0) {
                ids_ptr += best_shared_len;
                ids_len -= static_cast<int>(best_shared_len);
            } else {
                int rrc = -1;
                try { rrc = a.job->api->reset_slot(a.job->eng, a.slot_id); } catch (...) { rrc = -1; }
                if (rrc < 0) {
                    fail_slot(a, 500, "server_error", "Batch slot reset failed");
                    slot_used[a.slot_id] = false;
                    continue;
                }
            }

            int new_ctx = -1;
            try {
                new_ctx = a.job->api->prefill_slot(a.job->eng, a.slot_id, ids_ptr, ids_len, bf_logits.data());
            } catch (const std::exception& e) {
                fail_slot(a, 500, "server_error", std::string("Batch prefill failed: ") + e.what());
                slot_used[a.slot_id] = false;
                continue;
            } catch (...) {
                fail_slot(a, 500, "server_error", "Batch prefill failed (unknown error)");
                slot_used[a.slot_id] = false;
                continue;
            }
            const uint64_t suffix_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
            a.prefill_ns = (static_cast<int>(i) == best_anchor && best_members[i])
                ? (shared_prefill_ns + suffix_ns) : suffix_ns;

            if (new_ctx < 0) {
                fail_slot(a, 400, "invalid_request_error", "Prompt exceeds context window or prefill failed");
                slot_used[a.slot_id] = false;
                continue;
            }

            try {
                chat_turn_start start;
                start.prompt_tokens = static_cast<int>(a.prompt_tokens.size());
                start.cached_prompt_tokens = a.cached_prompt_tokens;
                a.sink->on_start(start);
                if (a.job->stream && a.ostream) {
                    a.ostream->start(a.output_prefill);
                }

                a.decode_start = clk::now();
                a.decode_started = true;

                const int tok = sample_from_bf16(a, bf_logits.data(), vocab, f32_logits);
                const bool hit_eos = !a.job->ignore_eos && a.generated_tokens >= a.job->min_tokens &&
                                     a.job->model->is_eos_token(tok);
                if (hit_eos) {
                    finish_slot(a, chat_finish::STOP, true, new_ctx);
                    slot_used[a.slot_id] = false;
                    continue;
                }

                emit_token_text(a, tok);
                a.generated_tokens = 1;
                a.next_token = tok;

                if (a.generated_tokens >= a.job->max_tokens ||
                    new_ctx + 1 >= a.job->model->max_context_length()) {
                    finish_slot(a, chat_finish::LENGTH, true, new_ctx);
                    slot_used[a.slot_id] = false;
                    continue;
                }

                active.push_back(std::move(batch[i]));
            } catch (const std::exception& e) {
                fail_slot(a, 500, "server_error", std::string("Batch token emission failed: ") + e.what());
                slot_used[a.slot_id] = false;
            } catch (...) {
                fail_slot(a, 500, "server_error", "Batch token emission failed (unknown error)");
                slot_used[a.slot_id] = false;
            }
        }
    }

    void run_loop() {
        std::vector<uint16_t> bf_logits;
        std::vector<float> f32_logits;
        std::vector<int> slot_ids;
        std::vector<int> tok_ids;

        for (;;) {
            LeaseHooks hooks;
            int max_batch = 8;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] {
                    return stopping_.load() || (evicting_count_ == 0 && !pending_.empty());
                });
                if (stopping_.load()) {
                    while (!pending_.empty()) {
                        auto j = std::move(pending_.front());
                        pending_.pop_front();
                        lock.unlock();
                        if (j && j->on_done) j->on_done();
                        lock.lock();
                    }
                    idle_cv_.notify_all();
                    break;
                }
                // Brief burst-coalescing window so simultaneous swarm requests arrive together
                // and can share prefix prefill via fork_slot().
                max_batch = std::max(1, pending_.front()->api->max_batch);
                if (coalesce_ms_ > 0 && (int)pending_.size() < max_batch && evicting_count_ == 0) {
                    const auto deadline = clk::now() + std::chrono::milliseconds(coalesce_ms_);
                    cv_.wait_until(lock, deadline, [this, max_batch] {
                        return stopping_.load() || evicting_count_ > 0 || (int)pending_.size() >= max_batch;
                    });
                }
                if (stopping_.load() || evicting_count_ > 0 || pending_.empty()) continue;
                acquiring_ = true;
                hooks = hooks_;
            }

            // Acquire ONE exclusive NPU lease for the entire active batch burst.
            bool have_lease = true;
            if (hooks.acquire_exclusive) {
                have_lease = hooks.acquire_exclusive(abort_acquire_);
            }
            if (!have_lease || stopping_.load() || abort_acquire_.load()) {
                if (have_lease && hooks.release_exclusive) {
                    hooks.release_exclusive();
                }
                std::deque<std::unique_ptr<Job>> dropped;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    acquiring_ = false;
                    if (stopping_.load()) dropped.swap(pending_);
                }
                idle_cv_.notify_all();
                for (auto& j : dropped) {
                    if (j && j->on_done) j->on_done();
                }
                if (stopping_.load()) break;
                continue;
            }

            std::vector<std::unique_ptr<ActiveSlot>> active;
            std::vector<bool> slot_used(static_cast<size_t>(max_batch), false);
            LFM3* last_model = nullptr;
            const lfm3_batch_api* last_api = nullptr;
            void* last_eng = nullptr;
            std::function<void()> last_invalidate;

            try {
                while (!stopping_.load()) {
                    // Pull pending jobs that fit into free slots (same engine) and register cancel tokens atomically.
                    std::vector<std::unique_ptr<Job>> incoming;
                    {
                        std::lock_guard<std::mutex> lock(mu_);
                        acquiring_ = false;
                        while (!pending_.empty() && (int)(active.size() + incoming.size()) < max_batch) {
                            if (last_eng && pending_.front()->eng != last_eng && !active.empty()) break;
                            auto j = std::move(pending_.front());
                            pending_.pop_front();
                            if (last_eng != j->eng) {
                                max_batch = std::max(1, j->api->max_batch);
                                slot_used.assign(static_cast<size_t>(max_batch), false);
                            }
                            last_model = j->model;
                            last_api = j->api;
                            last_eng = j->eng;
                            last_invalidate = j->on_burst_invalidate;
                            active_eng_ = last_eng;
                            if (j->cancel) active_cancels_.push_back(j->cancel);
                            incoming.push_back(std::move(j));
                        }
                    }

                    if (!incoming.empty()) {
                        admit_new_jobs(incoming, active, slot_used, bf_logits, f32_logits);
                        update_active_cancels(active);
                    }

                    if (active.empty()) {
                        std::lock_guard<std::mutex> lock(mu_);
                        if (pending_.empty() || evicting_count_ > 0) break;
                        last_eng = nullptr;
                        continue;
                    }

                    // Filter out cancelled slots before launching NPU step.
                    for (size_t i = 0; i < active.size();) {
                        if (active[i]->job->cancel && active[i]->job->cancel->cancelled()) {
                            const int ctx_now = active[i]->job->api->slot_ctx(active[i]->job->eng, active[i]->slot_id);
                            finish_slot(*active[i], chat_finish::CANCEL, true, ctx_now);
                            slot_used[active[i]->slot_id] = false;
                            active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                        } else {
                            ++i;
                        }
                    }
                    if (active.empty()) continue;

                    // One synchronized persistent B=1..8 NPU decode step across all active agents.
                    const int B = static_cast<int>(active.size());
                    const lfm3_batch_api* api = active[0]->job->api;
                    void* eng = active[0]->job->eng;
                    const int vocab = api->vocab_size;
                    if ((int)bf_logits.size() < B * vocab) bf_logits.resize(static_cast<size_t>(B) * vocab);

                    slot_ids.resize(static_cast<size_t>(B));
                    tok_ids.resize(static_cast<size_t>(B));
                    for (int b = 0; b < B; ++b) {
                        slot_ids[b] = active[b]->slot_id;
                        tok_ids[b] = active[b]->next_token;
                    }

                    int rc = -1;
                    try {
                        rc = api->decode_batch(eng, slot_ids.data(), tok_ids.data(), B, bf_logits.data());
                    } catch (const std::exception& e) {
                        for (auto& a : active) {
                            fail_slot(*a, 500, "server_error", std::string("Batch decode failed: ") + e.what());
                            slot_used[a->slot_id] = false;
                        }
                        active.clear();
                        break;
                    } catch (...) {
                        for (auto& a : active) {
                            fail_slot(*a, 500, "server_error", "Batch decode failed (unknown error)");
                            slot_used[a->slot_id] = false;
                        }
                        active.clear();
                        break;
                    }
                    if (rc != 0) {
                        for (auto& a : active) {
                            fail_slot(*a, 500, "server_error", "Batch decode returned error");
                            slot_used[a->slot_id] = false;
                        }
                        active.clear();
                        break;
                    }

                    // Sample, stream SSE delta, and retire any finished agents.
                    for (int b = B - 1; b >= 0; --b) {
                        auto& a = *active[b];
                        const int ctx_now = api->slot_ctx(eng, a.slot_id);
                        if (a.job->cancel && a.job->cancel->cancelled()) {
                            finish_slot(a, chat_finish::CANCEL, true, ctx_now);
                            slot_used[a.slot_id] = false;
                            active.erase(active.begin() + b);
                            continue;
                        }
                        try {
                            const uint16_t* row = bf_logits.data() + static_cast<size_t>(b) * vocab;
                            const int tok = sample_from_bf16(a, row, vocab, f32_logits);
                            const bool hit_eos = !a.job->ignore_eos && a.generated_tokens >= a.job->min_tokens &&
                                                 a.job->model->is_eos_token(tok);
                            if (hit_eos) {
                                finish_slot(a, chat_finish::STOP, true, ctx_now);
                                slot_used[a.slot_id] = false;
                                active.erase(active.begin() + b);
                                continue;
                            }
                            emit_token_text(a, tok);
                            a.generated_tokens += 1;
                            a.next_token = tok;

                            if (a.generated_tokens >= a.job->max_tokens ||
                                ctx_now + 1 >= a.job->model->max_context_length()) {
                                finish_slot(a, chat_finish::LENGTH, true, ctx_now);
                                slot_used[a.slot_id] = false;
                                active.erase(active.begin() + b);
                            }
                        } catch (const std::exception& e) {
                            fail_slot(a, 500, "server_error", std::string("Batch step failed: ") + e.what());
                            slot_used[a.slot_id] = false;
                            active.erase(active.begin() + b);
                        } catch (...) {
                            fail_slot(a, 500, "server_error", "Batch step failed (unknown error)");
                            slot_used[a.slot_id] = false;
                            active.erase(active.begin() + b);
                        }
                    }
                    update_active_cancels(active);
                }
            } catch (const std::exception& e) {
                header_print("ERROR", std::string("Lfm3BatchScheduler fatal loop error: ") + e.what());
                for (auto& a : active) {
                    fail_slot(*a, 500, "server_error", std::string("Batch scheduler error: ") + e.what());
                    slot_used[a->slot_id] = false;
                }
                active.clear();
            } catch (...) {
                header_print("ERROR", "Lfm3BatchScheduler unknown fatal loop error");
                for (auto& a : active) {
                    fail_slot(*a, 500, "server_error", "Batch scheduler unknown error");
                    slot_used[a->slot_id] = false;
                }
                active.clear();
            }

            // Clean up any remaining active slots on stop().
            for (auto& a : active) {
                const int ctx_now = a->job->api->slot_ctx(a->job->eng, a->slot_id);
                finish_slot(*a, chat_finish::CANCEL, true, ctx_now);
                slot_used[a->slot_id] = false;
            }
            active.clear();
            update_active_cancels(active);

            // Stop persistent NPU overlay and invalidate AutoModel live context so any subsequent
            // non-batch request (/api/chat, /v1/responses, constrained /v1/chat/completions) never sees stale KV.
            if (last_api && last_eng) {
                try { last_api->stop_persist(last_eng); } catch (...) {}
            }
            if (last_model) {
                try { last_model->invalidate_live_context(); } catch (...) {}
            }
            if (last_invalidate) {
                try { last_invalidate(); } catch (...) {}
            }
            if (hooks.release_exclusive) {
                hooks.release_exclusive();
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                acquiring_ = false;
                active_eng_ = nullptr;
            }
            idle_cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::deque<std::unique_ptr<Job>> pending_;
    std::vector<std::shared_ptr<CancellationToken>> active_cancels_;
    LeaseHooks hooks_;
    std::thread worker_;
    int coalesce_ms_ = 4;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> abort_acquire_{false};
    std::atomic<uint64_t> seed_counter_{1};
    bool acquiring_ = false;
    int evicting_count_ = 0;
    void* active_eng_ = nullptr;
    bool stopped_ = false;
};
