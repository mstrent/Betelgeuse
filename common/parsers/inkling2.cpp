#include "parsers.h"

// Inkling 2: a turn is a run of <|message_model|>{<|content_thinking|>|<|content_text|>|name<|content_invoke_tool_json|>}...<|end_message|> parts.
// No grammar: the channel special tokens make the output unambiguous and the native engine samples without grammars.
common_chat_params common_chat_params_init_inkling2(const common_chat_template & tmpl,
                                                    const autoparser::generation_params & inputs) {
    const std::string MSG   = "<|message_model|>";
    const std::string TEXT  = "<|content_text|>";
    const std::string THINK = "<|content_thinking|>";
    const std::string CALL  = "<|content_invoke_tool_json|>";
    const std::string END   = "<|end_message|>";

    // the template ignores enable_thinking and defaults reasoning_effort to 0.9, so pass "none" explicitly
    std::optional<json> extra;
    if (!inputs.enable_thinking) {
        extra = json{{"reasoning_effort", "none"}};
    }

    common_chat_params data;
    data.prompt             = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, extra);
    data.generation_prompt  = "";   // the model opens its own <|message_model|>
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking  = true;
    data.thinking_start_tag = THINK;
    data.thinking_end_tags  = {END};
    data.preserved_tokens   = {MSG, TEXT, THINK, CALL, END};

    const bool has_tools         = inputs.tools.is_array() && !inputs.tools.empty() &&
                                   inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    const bool extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto open = p.optional(p.literal(MSG));

        auto thinking = extract_reasoning
            ? p.rule("thinking", open + p.literal(THINK) + p.reasoning(p.until(END)) + p.optional(p.literal(END)))
            : p.rule("thinking", open + p.atomic(p.content(p.literal(THINK) + p.until(END))) + p.optional(p.literal(END)));   // raw, emitted whole
        auto text = p.rule("text", open + p.literal(TEXT) + p.content(p.until(END)) + p.optional(p.literal(END)));

        std::vector<common_peg_parser> parts = {thinking, text};
        if (has_tools) {
            foreach_function(inputs.tools, [&](size_t i, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                const auto        schema   = common_chat_tool_parameters(function);
                // {"name":"<name>","args":<object>}, rendered compactly by the template; spaces tolerated
                parts.push_back(p.rule("tool-" + std::to_string(i), p.tool(
                    p.tool_open(open + p.tool_name(p.literal(name)) + p.literal(CALL) + p.literal("{") + p.space() +
                                p.literal("\"name\"") + p.space() + p.literal(":") + p.space() + p.literal(json(name).dump()) +
                                p.space() + p.literal(",") + p.space() + p.literal("\"args\"") + p.space() + p.literal(":") + p.space()) +
                    p.tool_args(p.schema(p.json(), "tool-" + std::to_string(i) + "-schema", schema)) +
                    p.tool_close(p.space() + p.literal("}") + p.optional(p.literal(END))))));
            });
        }

        // any order of parts (calls may follow or precede thinking); output that does not open with a channel marker is plain content
        auto plain = p.negate(p.literal(MSG)) + p.negate(p.literal(THINK)) + p.negate(p.literal(TEXT)) + p.content(p.rest());
        return p.choice({p.zero_or_more(p.choice(parts)) + p.space() + p.end(), plain + p.end()});
    });

    return data;
}
