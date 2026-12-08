/// \file modeling_lfm3.cpp
/// \brief LFM3 class
/// \note LiquidAI LFM3: ChatML, `<think>` opened by the template when thinking is on, Qwen-style XML tool calls.

#include "AutoModel/modeling_lfm3.hpp"
#include "AutoModel/model_request_error.hpp"
#include "chat/chat_continue.hpp"
#include "models/lfm3/flm/aie2p/lfm3_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

/************              LFM3 family            **************/
LFM3::LFM3(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "LFM3") {}

void LFM3::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    this->sampler.reset();
    this->enable_think = true;   // the upstream template thinks by default

    // LiquidAI's recommendation for chat, tool use and agents: temperature 0.1, top_k 50, repetition_penalty 1.1
    // (no top_p / min_p filtering)
    sampler_config config;
    config.top_k = 50;
    config.top_p = 1.0f;
    config.min_p = 0.0f;
    config.temperature = 0.1f;
    config.rep_penalty = 1.1f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    _prefix_attach(lm_engine, lfm3_npu_state_api(lm_engine));
}

void LFM3::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
    this->tokenizer->is_doubled_encoded = true;   // byte-level BPE, like LFM2
}

std::string LFM3::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    return this->apply_chat_template_with_think(messages, std::move(tools), this->enable_think, continue_final_message);
}

std::string LFM3::apply_chat_template_with_think(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool think_on, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = think_on;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

LFM3::BatchPromptRender LFM3::prepare_batch_prompt(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool think_on, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = think_on;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;

    BatchPromptRender out;
    std::string continued_turn;
    if (!continue_final_message) {
        inputs.add_generation_prompt = true;
        try {
            out.text = this->chat_tmpl->apply(inputs, opt);
        } catch (const minja::TemplateException& e) {
            throw ModelRequestError(400, false, std::string("chat template: ") + e.what(), "invalid_request_error");
        }
    } else {
        if (inputs.messages.empty() || inputs.messages.back().value("role", "") != "assistant") {
            throw ModelRequestError(400, false, "continue_final_message requires the last message to have role \"assistant\"",
                                    "invalid_request_error");
        }
        const auto render = [&](const nlohmann::ordered_json& msgs, bool add_generation_prompt) {
            minja::chat_template_inputs chat = inputs;
            chat.messages = msgs;
            chat.add_generation_prompt = add_generation_prompt;
            return this->chat_tmpl->apply(chat, opt);
        };
        try {
            chat_continued continued = chat_continue_prompt(render, inputs.messages);
            out.text = std::move(continued.prompt);
            continued_turn = std::move(continued.turn);
        } catch (const minja::TemplateException& e) {
            throw ModelRequestError(400, false, std::string("chat template: ") + e.what(), "invalid_request_error");
        } catch (const std::invalid_argument& e) {
            throw ModelRequestError(400, false, e.what(), "invalid_request_error");
        }
    }

    out.tokens = this->tokenizer->encode(out.text);
    if (continue_final_message) {
        out.prompt_tail = std::move(continued_turn);
    } else {
        constexpr size_t PROMPT_TAIL_TOKENS = 32;
        const size_t start = out.tokens.size() > PROMPT_TAIL_TOKENS ? out.tokens.size() - PROMPT_TAIL_TOKENS : 0;
        for (size_t i = start; i < out.tokens.size(); ++i) {
            out.prompt_tail += this->token_text(out.tokens[i]);
        }
    }
    return out;
}

const lfm3_batch_api* LFM3::batch_api() const {
    if (!this->lm_engine) return nullptr;
    using fn_t = const lfm3_batch_api* (*)(void*);
#ifdef _WIN32
    static fn_t fn = []() -> fn_t {
        HMODULE mod = GetModuleHandleA("lfm3_npu.dll");
        return mod ? reinterpret_cast<fn_t>(GetProcAddress(mod, "lfm3_npu_batch_api")) : nullptr;
    }();
#else
    static fn_t fn = reinterpret_cast<fn_t>(dlsym(RTLD_DEFAULT, "lfm3_npu_batch_api"));
#endif
    if (!fn) return nullptr;
    return fn(static_cast<void*>(this->lm_engine));
}

bool LFM3::is_eos_token(int id) const {
    return std::find(this->eos_token_ids.begin(), this->eos_token_ids.end(), id) != this->eos_token_ids.end();
}

bool LFM3::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else { // a plain text prompt, usually from the CLI
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // Prefix slots. The generation prompt ("<|im_start|>assistant\n<think>" or "...<think></think>") is how the next turn
    // renders this reply's header (a token prefix of it either way): save the whole prompt. Boundary marker "<|im_start|>user".
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|im_start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();

    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string LFM3::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string LFM3::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
