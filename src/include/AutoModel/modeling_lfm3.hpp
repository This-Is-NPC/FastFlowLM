/// \file modeling_lfm3.hpp
/// \brief LFM3 class
/// \note LiquidAI LFM3 (conv + sliding-window + full attention), ChatML template with a thinking switch.

#pragma once
#include "AutoModel/automodel.hpp"

struct lfm3_batch_api;

/************              LFM3 family            **************/
class LFM3 : public AutoModel {
private:
    /// the template opens a reasoning block (`<think>`) by default; turning it off renders `<think></think>`
    bool enable_think = true;

    void setup_tokenizer(std::string model_path);

public:
    LFM3(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    struct BatchPromptRender {
        std::string text;
        std::string prompt_tail;
        std::vector<int> tokens;
    };

    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    std::string apply_chat_template_with_think(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool think_on, bool continue_final_message = false);

    /// \brief Multi-slot persistent B=1..8 batching accessors for continuous-batching server scheduling.
    ///        All batch helpers are non-mutating on enable_think and continued_turn_.
    BatchPromptRender prepare_batch_prompt(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool think_on, bool continue_final_message = false);
    const lfm3_batch_api* batch_api() const;
    void* batch_engine_ptr() const { return static_cast<void*>(this->lm_engine); }
    Tokenizer* batch_tokenizer() const { return this->tokenizer.get(); }
    const std::vector<int>& eos_ids() const { return this->eos_token_ids; }
    bool is_eos_token(int id) const;
    bool is_normal_token_id(int id) { return this->is_normal_token(id); }
    std::string decode_token_text(int id) { return this->token_text(id); }
    void invalidate_live_context() { this->clear_context(); }
    sampler_config default_sampler_config() const { return this->loaded_sampler_config; }
    int max_context_length() const { return static_cast<int>(this->MAX_L); }
    bool default_thinking_enabled() const { return this->loaded_thinking; }
    bool thinking_enabled() const override {
        return this->enable_think;
    }
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief enable_think / toggle_think / reasoning_effort ("none" turns thinking off) and everything the base class handles
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think") {
            try {
                this->enable_think = std::any_cast<bool>(value);
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            try {
                const std::string effort = std::any_cast<std::string>(value);
                if (effort == "high" || effort == "medium" || effort == "low")
                    this->enable_think = true;
                else if (effort == "none")
                    this->enable_think = false;
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium' or 'high'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->enable_think = !this->enable_think;
            return true;
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
