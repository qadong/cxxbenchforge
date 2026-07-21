from __future__ import annotations

import json

import openai
import tiktoken

from config import get_env_str, get_model_config


global_input_token_count = 0
global_output_token_count = 0


class OpenAICompatBot:
    def __init__(self, system_prompt=None, model: str | None = None):
        api_key = get_env_str("CXXCRAFTER_API_KEY") or get_env_str("OPENAI_API_KEY")
        base_url = get_env_str("CXXCRAFTER_BASE_URL") or get_env_str("OPENAI_BASE_URL", None)
        _, resolved_model = get_model_config("model", "openai_compatible", "gpt-4o")

        self.messages = [{"role": "system", "content": system_prompt}]
        if base_url:
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = openai.OpenAI(api_key=api_key)
        self.model = model or resolved_model
        self.input_token_count = 0
        self.output_token_count = 0

    def inference(self, message=""):
        self.messages.append({"role": "user", "content": message})
        self._record_input_tokens(self.messages)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
        )
        content = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": content})
        self._record_output_tokens(content)
        return content

    def inference2(self, context=128000, message=""):
        self.messages.append({"role": "user", "content": message})
        total_length = self.calculate_total_length(self.messages)
        while total_length >= context and len(self.messages) > 1:
            self.messages.pop(1)
            total_length = self.calculate_total_length(self.messages)
        self._record_input_tokens(self.messages)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
        )
        content = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": content})
        self._record_output_tokens(content)
        return content

    def chat_with_tools(self, message: str = "", tools: list[dict] | None = None, tool_choice: str | dict = "auto"):
        global global_input_token_count, global_output_token_count

        if message:
            self.messages.append({"role": "user", "content": message})

        self._record_input_tokens(self.messages, tools=tools)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=tools,
            tool_choice=tool_choice,
        )
        response_message = response.choices[0].message
        assistant_message = {
            "role": "assistant",
            "content": response_message.content or "",
        }
        reasoning_content = self._get_response_extra_field(response_message, "reasoning_content")
        if reasoning_content:
            assistant_message["reasoning_content"] = reasoning_content
        if response_message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in response_message.tool_calls
            ]
        self.messages.append(assistant_message)

        output_text = response_message.content or ""
        if reasoning_content:
            output_text += reasoning_content
        if response_message.tool_calls:
            output_text += json.dumps(assistant_message["tool_calls"], ensure_ascii=False)
        self._record_output_tokens(output_text)
        return response_message

    def add_tool_result(self, tool_call_id: str, content: str):
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            }
        )

    def _get_encoding(self):
        try:
            return tiktoken.encoding_for_model(self.model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")

    def calculate_message_length(self, message):
        enc = self._get_encoding()
        return len(enc.encode(message or ""))

    def calculate_total_length(self, messages):
        enc = self._get_encoding()
        total_length = 0
        for message in messages:
            total_length += len(enc.encode(message.get("content", "") or ""))
            if message.get("tool_calls"):
                total_length += len(enc.encode(json.dumps(message["tool_calls"], ensure_ascii=False)))
            if message.get("tool_call_id"):
                total_length += len(enc.encode(message["tool_call_id"]))
            if message.get("reasoning_content"):
                total_length += len(enc.encode(message["reasoning_content"]))
        return total_length

    def _record_input_tokens(self, messages, tools: list[dict] | None = None):
        global global_input_token_count
        input_tokens = self.calculate_total_length(messages)
        if tools:
            input_tokens += self.calculate_message_length(json.dumps(tools, ensure_ascii=False))
        global_input_token_count += input_tokens
        self.input_token_count += input_tokens

    def _record_output_tokens(self, output_text: str | None):
        global global_output_token_count
        output_tokens = self.calculate_message_length(output_text or "")
        global_output_token_count += output_tokens
        self.output_token_count += output_tokens

    @staticmethod
    def _get_response_extra_field(response_message, field_name: str):
        value = getattr(response_message, field_name, None)
        if value is not None:
            return value
        model_extra = getattr(response_message, "model_extra", None)
        if isinstance(model_extra, dict):
            return model_extra.get(field_name)
        return None


# Backward-compatible aliases. All providers are treated as OpenAI-compatible.
GPTBot = OpenAICompatBot
DeepSeekBot = OpenAICompatBot
TongyiBot = OpenAICompatBot
GLMBot = OpenAICompatBot


def create_bot(system_prompt=None, *, purpose: str = "model", default_provider: str = "openai", default_model: str = "gpt-4o"):
    _, model = get_model_config(purpose, default_provider, default_model)
    return OpenAICompatBot(system_prompt, model=model)


def reset_global_token_counts():
    global global_input_token_count, global_output_token_count
    global_input_token_count = 0
    global_output_token_count = 0


def get_global_token_counts():
    return {
        "input_tokens": global_input_token_count,
        "output_tokens": global_output_token_count,
        "total_tokens": global_input_token_count + global_output_token_count,
    }
