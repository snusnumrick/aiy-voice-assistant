"""
AI Models with Tools module.

This module extends the base AI models to include functionality for using
various tools during the conversation process. It provides classes for
Claude AI and OpenAI models with tool-using capabilities.
"""

import asyncio
import copy
import json
import logging
import os
import sys
from collections.abc import AsyncGenerator, Coroutine
from typing import Any, Callable, Optional, Union

import aiohttp  # ty:ignore[unresolved-import]
from pydantic import BaseModel, Field

from src.ai_models import (
    ClaudeAIModel,
    GeminiAIModel,
    MessageList,
    OpenAIModel,
    ReasoningEffort,
    _to_openai_reasoning_effort,
    normalize_messages,
)
from src.config import Config
from src.tool_usage_stats import get_tool_usage_stats
from src.tools import (
    extract_sentences,
    get_timezone,
    get_token_count,
    retry_async_generator,
    yield_complete_sentences,
)

logger = logging.getLogger(__name__)
VALID_PROGRAMMATIC_ALLOWED_CALLERS = {
    "direct",
    "code_execution_20250825",
    "code_execution_20260120",
}
DEFAULT_PROGRAMMATIC_CODE_EXECUTION_ALLOWED_CALLERS = ["direct"]


class IncompleteToolCallError(Exception):
    """A generated tool call cannot safely be executed."""

    def __init__(self, tool_name: str, budget_exhausted: bool = False):
        self.tool_name = tool_name
        self.budget_exhausted = budget_exhausted
        super().__init__(f"Incomplete tool call: {tool_name}; max_tokens={budget_exhausted}")


class ToolParameter(BaseModel):
    """Represents a parameter for a tool."""

    name: str
    type: str
    description: str


class Tool(BaseModel):
    """Represents a tool that can be used by the AI model."""

    name: str
    description: str
    iterative: bool
    parameters: list[ToolParameter]
    processor: Callable[[dict[str, Any]], Coroutine[Any, Any, str]]
    required: list[str] = Field(default_factory=list)
    rule_instructions: dict[str, str] = Field(default_factory=dict)
    # When true, this tool is eligible to call Claude code_execution in programmatic mode.
    programmatic_code_execution_candidate: bool = False

    def __post_init__(self):
        """Validate that all required fields exist in parameters."""
        parameter_names = {p.name for p in self.parameters}
        for required in self.required:
            if required not in parameter_names:
                raise ValueError(f'Required field "{required}" does not exist in parameters')


class ClaudeAIModelWithTools(ClaudeAIModel):
    """
    A class representing an AI model with tool-using capabilities.

    This class extends the base ClaudeAIModel to include functionality for using
    various tools during the conversation process.
    """

    def __init__(
        self, config: Config, timezone: str = "", tools: Optional[list[Tool]] = None
    ) -> None:
        """
        Initialize the ClaudeAIModelWithTools instance.

        Args:
            config (Config): Configuration object for the AI model.
            timezone (str): Timezone string for timestamp generation.
            tools (Optional[List[Tool]]): List of Tool objects available to the model.
        """
        super().__init__(config, timezone=timezone)
        self.tools = {t.name: t for t in tools} if tools else {}
        self.tools_description = self._create_tools_description(tools) if tools else []
        self.tools_processors = {t.name: t.processor for t in tools} if tools else {}
        self.tool_usage_stats = get_tool_usage_stats(config)
        self.cost_per_turn_logging_enabled = bool(config.get("cost_per_turn_logging_enabled", False))
        self.programmatic_tool_calling_enabled = bool(
            config.get("claude_enable_programmatic_tool_calling", False)
        )
        self.programmatic_append_followup_text = bool(
            config.get("claude_programmatic_append_followup_text", True)
        )
        self.programmatic_tool_followup_text = str(
            config.get("claude_programmatic_tool_followup_text", "Continue.")
        ).strip() or "Continue."
        self.programmatic_code_execution_type = str(
            config.get("claude_programmatic_code_execution_type", "code_execution_20260120")
        ).strip() or "code_execution_20260120"
        self.programmatic_code_execution_name = str(
            config.get("claude_programmatic_code_execution_name", "code_execution")
        ).strip() or "code_execution"
        self.programmatic_require_eligible_tools = bool(
            config.get("claude_programmatic_require_eligible_tools", True)
        )
        configured_callers = config.get(
            "claude_programmatic_allowed_callers",
            [self.programmatic_code_execution_type],
        )
        configured_items: list[str]
        if isinstance(configured_callers, list):
            configured_items = [str(caller).strip() for caller in configured_callers]
        elif configured_callers is None:
            configured_items = []
        else:
            configured_items = [str(configured_callers).strip()]
        invalid_callers = [
            caller
            for caller in configured_items
            if caller and caller not in VALID_PROGRAMMATIC_ALLOWED_CALLERS
        ]
        if invalid_callers:
            logger.warning(
                "Ignoring invalid claude_programmatic_allowed_callers values: %s. "
                "Allowed values: %s",
                invalid_callers,
                sorted(VALID_PROGRAMMATIC_ALLOWED_CALLERS),
            )
        self.programmatic_candidate_allowed_callers: list[str] = []
        seen_valid_callers = set()
        for caller in configured_items:
            if (
                caller
                and caller in VALID_PROGRAMMATIC_ALLOWED_CALLERS
                and caller not in seen_valid_callers
            ):
                self.programmatic_candidate_allowed_callers.append(caller)
                seen_valid_callers.add(caller)
        if not self.programmatic_candidate_allowed_callers:
            fallback_caller = (
                self.programmatic_code_execution_type
                if self.programmatic_code_execution_type in VALID_PROGRAMMATIC_ALLOWED_CALLERS
                else "code_execution_20260120"
            )
            self.programmatic_candidate_allowed_callers = [fallback_caller]
        self.programmatic_candidate_tool_names = {
            name
            for name, tool in self.tools.items()
            if getattr(tool, "programmatic_code_execution_candidate", False)
        }

        # Per-request runtime overrides (set by ConversationManager).
        self._runtime_tool_names: Optional[set] = None
        self._runtime_response_max_tokens: Optional[int] = None
        self._runtime_system_blocks: Optional[list[dict[str, Any]]] = None
        self._usage_depth = 0
        self._turn_usage_accumulator: dict[str, int] = self._new_usage_totals()
        self._last_turn_usage: Optional[dict[str, int]] = None
        self._last_turn_cost_usd: Optional[float] = None
        self._tool_provenance_messages: list[dict[str, str]] = []

        # Optional prompt caching/programmatic beta headers; default off.
        beta_values = []
        if config.get("claude_enable_prompt_caching", False):
            beta_values.append(
                str(
                    config.get(
                        "claude_prompt_caching_beta_header",
                        "prompt-caching-2024-07-31",
                    )
                ).strip()
            )

        if self.programmatic_tool_calling_enabled:
            programmatic_beta = str(
                config.get("claude_programmatic_tool_beta_header", "")
            ).strip()
            if programmatic_beta:
                beta_values.append(programmatic_beta)

        beta_header = self._merge_beta_headers(beta_values)
        if beta_header:
            self.headers["anthropic-beta"] = beta_header

        if config.get("claude_use_search", False):
            # Build user_location for Claude web_search tool
            def _build_user_location(timezone: str) -> dict:
                try:
                    import geocoder  # lazy import to avoid test import issues

                    g = geocoder.ip("me")
                    country_code = getattr(g, "country_code", None)
                    country = country_code or getattr(g, "country", None) or ""
                    return {
                        "type": "approximate",
                        "city": getattr(g, "city", None) or "",
                        "region": getattr(g, "state", None) or "",
                        "country": country,
                        "timezone": timezone or "",
                    }
                except Exception:
                    # Fallback to timezone only
                    return {"type": "approximate", "timezone": timezone or ""}

            user_location = _build_user_location(timezone)
            self.tools_description.append(
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": config.get("claude_max_search_use", 5),
                    "user_location": user_location,
                }
            )

    def set_request_options(
        self,
        tool_names: Optional[set] = None,
        response_max_tokens: Optional[int] = None,
        system_blocks: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Set one-turn runtime options."""
        self._runtime_tool_names = tool_names
        self._runtime_response_max_tokens = response_max_tokens
        self._runtime_system_blocks = system_blocks

    def clear_request_options(self) -> None:
        """Clear one-turn runtime options."""
        self._runtime_tool_names = None
        self._runtime_response_max_tokens = None
        self._runtime_system_blocks = None

    def consume_tool_provenance_messages(self) -> list[dict[str, str]]:
        """Return and clear compact tool context that should persist in dialog history."""
        messages = self._tool_provenance_messages
        self._tool_provenance_messages = []
        return messages

    @staticmethod
    def _compact_tool_text(value: object, max_length: int = 700) -> str:
        text = str(value or "").replace("\n", " ").strip()
        text = " ".join(text.split())
        if len(text) <= max_length:
            return text
        return text[: max_length - 3].rstrip() + "..."

    def _record_tool_provenance(
        self, tool_name: str, tool_parameters: object, tool_result: object
    ) -> None:
        if tool_name == "send_email_to_user":
            parameters = tool_parameters if isinstance(tool_parameters, dict) else {}
            context = {
                key: parameters[key]
                for key in ("to", "subject")
                if key in parameters
            }
            self._tool_provenance_messages.append({
                "role": "assistant",
                "content": (
                    "[Email tool execution record: "
                    f"{self._compact_tool_text(context, 300)}. "
                    f"Result: {self._compact_tool_text(tool_result)}. "
                    "Use this recorded result when discussing whether email was sent.]"
                ),
            })
            return
        if tool_name not in {
            "internet_search",
            "list_web_search_reports",
            "get_web_search_report",
        }:
            return

        if isinstance(tool_parameters, dict):
            params = ", ".join(
                f"{key}={value!r}"
                for key, value in tool_parameters.items()
                if value not in (None, "")
            )
        else:
            params = self._compact_tool_text(tool_parameters, max_length=160)

        preview = self._compact_tool_text(tool_result)
        content = (
            "[Tool context retained for follow-up: "
            f"{tool_name}({params}) returned evidence this turn."
        )
        if preview:
            content += f" Evidence preview: {preview}"
        content += " Use this context before repeating a similar search.]"
        self._tool_provenance_messages.append({"role": "assistant", "content": content})

    @staticmethod
    def _merge_beta_headers(values: list[str]) -> str:
        merged: list[str] = []
        seen = set()
        for value in values:
            if not value:
                continue
            for token in str(value).split(","):
                normalized = token.strip()
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                merged.append(normalized)
        return ",".join(merged)

    def _has_active_programmatic_candidate(
        self, active_custom_tool_names: Optional[set]
    ) -> bool:
        candidates = set(self.programmatic_candidate_tool_names)
        if active_custom_tool_names is not None:
            candidates.intersection_update(active_custom_tool_names)
        return bool(candidates)

    def _build_programmatic_code_execution_tool(
        self, active_custom_tool_names: Optional[set]
    ) -> Optional[dict[str, Any]]:
        if not self.programmatic_tool_calling_enabled:
            return None
        has_candidate = self._has_active_programmatic_candidate(active_custom_tool_names)
        if self.programmatic_require_eligible_tools and not has_candidate:
            return None
        code_execution_tool: dict[str, Any] = {
            "type": self.programmatic_code_execution_type,
            "name": self.programmatic_code_execution_name,
            "allowed_callers": list(DEFAULT_PROGRAMMATIC_CODE_EXECUTION_ALLOWED_CALLERS),
        }
        return code_execution_tool

    def _decorate_programmatic_candidate_tool(self, tool_desc: dict[str, Any]) -> dict[str, Any]:
        """
        Constrain candidate tools to preferred callers in programmatic mode.
        """
        if not self.programmatic_tool_calling_enabled:
            return tool_desc
        tool_name = tool_desc.get("name")
        if not tool_name or tool_name not in self.programmatic_candidate_tool_names:
            return tool_desc
        updated = dict(tool_desc)
        updated["allowed_callers"] = list(self.programmatic_candidate_allowed_callers)
        return updated

    def _get_runtime_tools_description(self) -> list[dict]:
        allowed = set(self._runtime_tool_names) if self._runtime_tool_names is not None else None
        filtered: list[dict] = []
        for desc in self.tools_description:
            desc_name = desc.get("name")
            desc_type = desc.get("type")
            if allowed is None:
                filtered.append(self._decorate_programmatic_candidate_tool(desc))
                continue
            if desc_type == "web_search_20250305":
                # Treat built-in Claude search as selected by either explicit web_search or internet_search.
                if "web_search" in allowed or "internet_search" in allowed:
                    filtered.append(desc)
                continue
            if desc_name and desc_name in allowed:
                filtered.append(self._decorate_programmatic_candidate_tool(desc))

        active_custom_tool_names = (
            set(self.tools.keys())
            if allowed is None
            else set(self.tools.keys()).intersection(allowed)
        )
        programmatic_tool = self._build_programmatic_code_execution_tool(active_custom_tool_names)
        if programmatic_tool is not None:
            already_present = any(
                isinstance(tool, dict)
                and tool.get("name") == programmatic_tool.get("name")
                and tool.get("type") == programmatic_tool.get("type")
                for tool in filtered
            )
            if not already_present:
                filtered.append(programmatic_tool)
        return filtered

    def _append_programmatic_tool_followup_message(self, message_list: list[dict[str, Any]]) -> None:
        """
        Programmatic tool calling requires the final input message to be user text
        after tool_result. Add a short follow-up user message when enabled.
        """
        if not (
            self.programmatic_tool_calling_enabled
            and self.programmatic_append_followup_text
            and message_list
        ):
            return
        last_message = message_list[-1]
        if last_message.get("role") != "user":
            return
        content = last_message.get("content")
        if not isinstance(content, list):
            return
        has_tool_result = any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        )
        if not has_tool_result:
            return
        message_list.append({"role": "user", "content": self.programmatic_tool_followup_text})

    def _apply_hybrid_message_cache_breakpoint(
        self, non_system_message: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Add a cache breakpoint in message history for long conversations.

        Hybrid mode keeps explicit system caching and adds one message-level
        breakpoint so Claude can auto-reuse older user/assistant turns.
        """
        if not (
            self.config.get("claude_enable_prompt_caching", False)
            and self.config.get("claude_prompt_caching_hybrid_enabled", False)
        ):
            return non_system_message

        min_messages = int(self.config.get("claude_hybrid_cache_min_messages", 6))
        recent_uncached = int(self.config.get("claude_hybrid_cache_recent_uncached_messages", 2))
        if len(non_system_message) < max(1, min_messages):
            return non_system_message

        messages = copy.deepcopy(non_system_message)

        # Keep the latest messages mutable; place breakpoint before that tail.
        start_index = len(messages) - 1 - max(0, recent_uncached)
        if start_index < 0:
            return messages

        breakpoint_index: Optional[int] = None
        for idx in range(start_index, -1, -1):
            content = messages[idx].get("content")
            if isinstance(content, str):
                breakpoint_index = idx
                break
            if isinstance(content, list):
                has_text_block = any(
                    isinstance(block, dict) and block.get("type") == "text" and "text" in block
                    for block in content
                )
                if has_text_block:
                    breakpoint_index = idx
                    break

        if breakpoint_index is None:
            return messages

        content = messages[breakpoint_index].get("content")
        if isinstance(content, str):
            messages[breakpoint_index]["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            return messages

        if isinstance(content, list):
            # Respect any existing cache breakpoint.
            if any(
                isinstance(block, dict) and "cache_control" in block
                for block in content
            ):
                return messages
            for block_idx in range(len(content) - 1, -1, -1):
                block = content[block_idx]
                if isinstance(block, dict) and block.get("type") == "text" and "text" in block:
                    updated = dict(block)
                    updated["cache_control"] = {"type": "ephemeral"}
                    content[block_idx] = updated
                    break
        return messages

    @staticmethod
    def _new_usage_totals() -> dict[str, int]:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    def _merge_usage(self, usage: dict[str, Any]) -> None:
        if not isinstance(usage, dict):
            return
        for key in self._turn_usage_accumulator.keys():
            value = usage.get(key)
            if value is None:
                continue
            try:
                self._turn_usage_accumulator[key] += int(value)
            except Exception:
                continue

    def _record_usage_from_event(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            return
        self._merge_usage(event.get("usage", {}))
        message = event.get("message")
        if isinstance(message, dict):
            self._merge_usage(message.get("usage", {}))
        delta = event.get("delta")
        if isinstance(delta, dict):
            self._merge_usage(delta.get("usage", {}))

    def _get_claude_cost_rates(self) -> dict[str, float]:
        return {
            "input_tokens": float(self.config.get("claude_cost_input_per_million", 0.0)),
            "output_tokens": float(self.config.get("claude_cost_output_per_million", 0.0)),
            "cache_creation_input_tokens": float(
                self.config.get("claude_cost_cache_write_per_million", 0.0)
            ),
            "cache_read_input_tokens": float(self.config.get("claude_cost_cache_read_per_million", 0.0)),
        }

    def _compute_turn_cost_usd(self, usage: dict[str, int]) -> Optional[float]:
        rates = self._get_claude_cost_rates()
        if not any(v > 0 for v in rates.values()):
            return None
        scale = 1_000_000.0
        total = 0.0
        for key, rate_per_million in rates.items():
            total += (float(usage.get(key, 0)) / scale) * rate_per_million
        return total

    def get_last_turn_usage(self) -> Optional[dict[str, int]]:
        if self._last_turn_usage is None:
            return None
        return dict(self._last_turn_usage)

    def get_last_turn_cost_usd(self) -> Optional[float]:
        return self._last_turn_cost_usd

    @staticmethod
    def _create_tools_description(tools: list[Tool]) -> list[dict]:
        """
        Create a list of tool descriptions for the AI model.

        Args:
            tools (List[Tool]): List of Tool objects.

        Returns:
            List[Dict]: List of tool descriptions.
        """
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        p.name: {"type": p.type, "description": p.description} for p in t.parameters
                    },
                    "required": t.required,
                },
            }
            for t in tools
        ]

    def get_response(
        self, messages: MessageList, reasoning_effort: Optional[Union[str, ReasoningEffort]] = None
    ) -> str:
        """
        Generate a response using the AI model with tool capabilities.

        Args:
            messages (List[Dict[str, str]]): A list of message dictionaries representing the conversation history.

        Returns:
            str: The generated response.
        """
        messages = normalize_messages(messages)

        response_dict = self._get_response(messages, reasoning_effort=reasoning_effort)
        response_text = ""
        messages.append({"role": "assistant", "content": response_dict["content"]})
        for content in response_dict["content"]:
            if content["type"] == "text":
                response_text += content["text"]
            elif content["type"] == "tool_use":
                response_text += self._process_tool_use(
                    content,
                    messages,
                    reasoning_effort=reasoning_effort,
                )
        return response_text

    def _process_tool_use(
        self,
        content: dict,
        messages: list[dict[str, Any]],
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> str:
        """Process a tool use request and generate a response."""
        tool_name = content["name"]
        tool_use_id = content["id"]
        tool_parameters = content["input"]
        if self.tool_usage_stats:
            self.tool_usage_stats.record_call(tool_name)
        tool_processor = self.tools_processors[tool_name]
        tool_result = asyncio.run(tool_processor(tool_parameters))
        self._record_tool_provenance(tool_name, tool_parameters, tool_result)
        if self.tools[tool_name].iterative:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "content": tool_result,
                            "tool_use_id": tool_use_id,
                        }
                    ],
                }
            )
            self._append_programmatic_tool_followup_message(messages)
            return self.get_response(messages, reasoning_effort=reasoning_effort)
        return ""

    @retry_async_generator()
    async def _get_response_async(
        self,
        messages: list[dict[str, Any]],
        streaming=False,
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
        response_max_tokens: Optional[int] = None,
    ) -> AsyncGenerator[dict, None]:
        """
        Asynchronously get responses from the AI model.

        This method sends messages to the AI model and yields the response events.

        Args:
            messages (List[Dict[str, str]]): List of message dictionaries to send to the model.
            streaming (bool): Whether to use streaming mode for the response.

        Yields:
            dict: Response events from the AI model.
        """
        system_message_combined = " ".join(
            [m["content"] for m in messages if m["role"] == "system"]
        )
        non_system_message = [m for m in messages if m["role"] != "system"]
        non_system_message = self._apply_hybrid_message_cache_breakpoint(non_system_message)
        selected_tools = self._get_runtime_tools_description()
        max_tokens = (
            self._runtime_response_max_tokens
            if self._runtime_response_max_tokens is not None
            else self.max_tokens
        )

        if response_max_tokens is not None:
            max_tokens = response_max_tokens

        data = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": non_system_message,
            "stream": streaming,
        }
        self._apply_reasoning_config(data, reasoning_effort=reasoning_effort)
        if selected_tools:
            data["tools"] = selected_tools
        if self._runtime_system_blocks:
            data["system"] = self._runtime_system_blocks
        elif system_message_combined:
            data["system"] = system_message_combined

        async with aiohttp.ClientSession() as session:
            async with session.post(self.url, headers=self.headers, json=data) as response:
                # Check for immediate HTTP errors (e.g., authentication)
                if response.status in (401, 403):
                    body = await response.text()
                    try:
                        err = json.loads(body)
                        msg = err.get("error", {}).get("message") or body
                    except Exception:
                        msg = body
                    from src.tools import NonRetryableError

                    raise NonRetryableError(f"Claude error: {msg}")
                # For other non-OK statuses, try to extract message but allow retry
                if response.status >= 400 and response.status not in (401, 403):
                    body = await response.text()
                    try:
                        err = json.loads(body)
                        yield {
                            "type": "error",
                            "error": {"message": err.get("error", {}).get("message", body)},
                        }
                    except Exception:
                        yield {"type": "error", "error": {"message": body}}
                    return
                async for line in response.content:
                    if line:
                        line = line.decode("utf-8").strip()
                        if line.startswith("data: "):
                            line = line[6:]
                        if line.startswith("{"):
                            try:
                                event_data = json.loads(line)
                                self._record_usage_from_event(event_data)
                                yield event_data
                            except json.JSONDecodeError:
                                logger.error(f"Failed to decode JSON: {line}")
                                continue

    @retry_async_generator()
    async def get_response_async(
        self, messages: MessageList, reasoning_effort: Optional[Union[str, ReasoningEffort]] = None
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously process responses from the AI model and yield sentences.

        This method handles the streaming response from the AI model, processes tool
        usage, and yields complete sentences as they become available.

        Args:
           messages (MessageList): List of message dictionaries to send to the model.
           reasoning_effort (Optional[Union[str, ReasoningEffort]])

        Yields:
           str: Complete sentences from the AI model's response.

        Raises:
            Exception: If there's an error in processing the AI response.
        """
        messages = normalize_messages(messages)
        logger.debug(f"{self._time_str()}AI get_response_async: {messages[-2:]}")
        self._usage_depth += 1
        is_outer_call = self._usage_depth == 1
        if is_outer_call:
            self._tool_provenance_messages = []
            self._turn_usage_accumulator = self._new_usage_totals()
            self._last_turn_usage = None
            self._last_turn_cost_usd = None

        streaming = self.config.get("llm_streaming", False)
        try:
            if streaming:
                async for response in self._get_response_async_streaming(
                    messages,
                    reasoning_effort=reasoning_effort,
                ):
                    logger.debug(f"{self._time_str()}Claude: AI response: {response}")
                    yield response
            else:
                async for response in self._get_response_async_plain(
                    messages,
                    reasoning_effort=reasoning_effort,
                ):
                    logger.debug(f"{self._time_str()}AI response: {response}")
                    yield response
        except Exception as e:
            logger.error(f"Error in get_response_async: {str(e)}")
            raise
        finally:
            self._usage_depth = max(0, self._usage_depth - 1)
            if is_outer_call:
                self._last_turn_usage = dict(self._turn_usage_accumulator)
                self._last_turn_cost_usd = self._compute_turn_cost_usd(self._last_turn_usage)

    async def _get_response_async_plain(
        self,
        messages: list[dict[str, str]],
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> AsyncGenerator[str, None]:
        """Generate a plain (non-streaming) response asynchronously."""
        message_list = [m for m in messages]

        async for response_dict in self._get_response_async(
            message_list,
            streaming=False,
            reasoning_effort=reasoning_effort,
        ):
            logger.debug(
                f"get_response_async: {json.dumps(response_dict, indent=2, ensure_ascii=False)}"
            )
            if "usage" in response_dict:
                logger.debug(
                    f"tokens usage: {response_dict['usage']} vs estimate {get_token_count(message_list)}"
                )
            if "content" not in response_dict:
                logger.error(
                    f"No content in response: {json.dumps(response_dict, indent=2, ensure_ascii=False)}"
                )
                if "error" in response_dict:
                    response_dict["content"] = [
                        {"type": "text", "text": response_dict["error"]["message"]}
                    ]
                else:
                    return
            message_list.append({"role": "assistant", "content": response_dict["content"]})
            for content in response_dict["content"]:
                if content["type"] == "text":
                    yield content["text"]
                elif content["type"] == "tool_use":
                    async for response in self._process_tool_use_async(
                        content,
                        message_list,
                        reasoning_effort=reasoning_effort,
                    ):
                        yield response

    async def _process_tool_use_async(
        self,
        content: dict,
        message_list: list[dict[str, Any]],
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> AsyncGenerator[str, None]:
        """Process a tool use request asynchronously and generate a response."""
        tool_name = content["name"]
        tool_use_id = content["id"]
        tool_parameters = content["input"]
        if self.tool_usage_stats:
            self.tool_usage_stats.record_call(tool_name)
        tool_processor = self.tools_processors[tool_name]
        tool_result = await tool_processor(tool_parameters)
        self._record_tool_provenance(tool_name, tool_parameters, tool_result)
        if self.tools[tool_name].iterative:
            message_list.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "content": tool_result,
                            "tool_use_id": tool_use_id,
                        }
                    ],
                }
            )
            self._append_programmatic_tool_followup_message(message_list)
            async for response in self.get_response_async(
                message_list,
                reasoning_effort=reasoning_effort,
            ):
                yield response

    async def _get_tool_safe_stream(
        self, messages, reasoning_effort=None
    ) -> AsyncGenerator[dict, None]:
        """Retry generation before executing any tool from an incomplete response."""
        budget = self._runtime_response_max_tokens or self.max_tokens
        ceiling = max(budget, int(self.config.get("claude_tool_retry_max_tokens", 32768)))
        attempt = 0

        @retry_async_generator(max_retries=3)
        async def generate():
            nonlocal budget, attempt
            attempt += 1
            events = []
            tool_calls = []
            current = None
            stop_reason = None
            stopped = False
            async for event in self._get_response_async(
                messages, streaming=True, reasoning_effort=reasoning_effort,
                response_max_tokens=budget,
            ):
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "content_block_start":
                    block = event.get("content_block", {})
                    if block.get("type") == "tool_use":
                        current = {"name": block.get("name"), "input": "", "closed": False}
                        tool_calls.append(current)
                elif kind == "content_block_delta" and current is not None:
                    delta = event.get("delta", {})
                    if delta.get("type") == "input_json_delta":
                        current["input"] += delta.get("partial_json", "")
                elif kind == "content_block_stop" and current is not None:
                    current["closed"] = True
                    current = None
                elif kind == "message_delta":
                    stop_reason = event.get("delta", {}).get("stop_reason")
                elif kind == "message_stop":
                    stopped = True
                if not tool_calls:
                    if attempt == 1:
                        yield event
                elif (attempt == 1 and len(tool_calls) == 1
                      and kind == "content_block_start" and current is not None):
                    # Announce tool work immediately; hold arguments until validated.
                    yield event
                else:
                    events.append(event)
            for call in tool_calls:
                invalid = not call["closed"] or not stopped
                try:
                    parameters = json.loads(call["input"] or "{}")
                    invalid = invalid or not isinstance(parameters, dict)
                except json.JSONDecodeError:
                    invalid = True
                if invalid or stop_reason == "max_tokens":
                    exhausted = stop_reason == "max_tokens"
                    if exhausted:
                        previous = budget
                        budget = min(budget * 2, ceiling)
                        logger.warning("Tool generation exhausted %s tokens; next budget=%s",
                                       previous, budget)
                    raise IncompleteToolCallError(call["name"], exhausted)
            for event in events:
                yield event

        # Buffer only this provider response. Tools execute after validation, so retrying
        # cannot repeat an email that was already sent by an earlier response.
        async for event in generate():
            yield event

    async def _get_response_async_streaming(
        self,
        messages: list[dict[str, Any]],
        _is_continuation: bool = False,
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming response asynchronously.

        Args:
            messages (List[Dict[str, str]]): List of message dictionaries.

        Yields:
            str: Sentences from the AI model's response.

        Raises:
            Exception: If there's an error in processing the AI response.
        """
        message_list = messages.copy()
        current_text = ""
        current_tool_use = None
        assistant_message = ""
        expected_enumeration = [1]  # passed as a list to keep mutable
        text_yielded = False  # track if any text was sent to caller
        yielded_text = ""    # accumulate actual text sentences for continuation

        async def process_content_block_delta(
            _event: dict, _current_tool_use: Optional[dict] = None
        ) -> AsyncGenerator[str, None]:
            """
            Process a content block delta event.

            Args:
                _event (Dict): The event data.
                _current_tool_use (Optional[Dict]): The current tool use data, if any.

            Yields:
                str: Complete sentences extracted from the current text.
            """
            nonlocal current_text, expected_enumeration

            delta = _event.get("delta", {})
            if delta.get("type") == "text_delta":
                text = delta.get("text", "")
                current_text += text
                sentences = extract_sentences(current_text, expected_enumeration)

                if len(sentences) > 1:
                    for s in sentences[:-1]:
                        yield s
                    current_text = sentences[-1]

            elif delta.get("type") == "input_json_delta":
                if _current_tool_use is not None:
                    _current_tool_use["input"] = _current_tool_use.get(
                        "input",
                    ) + delta.get("partial_json", "")

        def process_content_block_start(_event: dict) -> Optional[dict]:
            """
            Process a content block start event.

            Args:
                _event (Dict): The event data.

            Returns:
                Optional[Dict]: The tool use data if it's a tool use event, None otherwise.
            """
            content_block = _event.get("content_block", {})
            if content_block.get("type") == "tool_use":
                return {
                    "type": "tool_use",
                    "name": content_block.get("name"),
                    "id": content_block.get("id"),
                    "input": "",
                }
            return None

        async def process_content_block_stop(
            _current_tool_use: Optional[dict],
            _current_text: str,
            _message_list: list[dict[str, str]],
        ) -> AsyncGenerator[str, None]:
            """
            Process a content block stop event.

            Args:
                _current_tool_use (Optional[Dict]): The current tool use data, if any.
                _current_text (str): The current text.
                _message_list (List[Dict[str, str]]): The list of messages in the conversation.

            Yields:
                str: Any remaining text and the result of processing tool use, if applicable.
            """
            sentences = extract_sentences(_current_text, expected_enumeration)
            for s in sentences:
                yield s

            if _current_tool_use:
                if not _current_tool_use.get("input", ""):
                    _current_tool_use["input"] = {}
                async for r in self._process_tool_use_streaming(
                    _current_tool_use,
                    _message_list,
                    reasoning_effort=reasoning_effort,
                ):
                    yield r

        async def process_message_stop(
            _message_list: list[dict[str, str]], _assistant_message: str
        ) -> AsyncGenerator[str, None]:
            """
            Process a message stop event.

            Args:
                _message_list (List[Dict[str, str]]): The list of messages in the conversation.
                _assistant_message (str): The complete assistant message.

            Yields:
                str: Any remaining text.
            """
            nonlocal current_text, current_tool_use

            if current_text:
                logger.debug(f"{self._time_str()}Yielding final text: {current_text}")
                _assistant_message += f"{current_text} "
                yield current_text

            _message_list.append({"role": "assistant", "content": _assistant_message})

        try:
            async for event in self._get_tool_safe_stream(
                message_list,
                reasoning_effort=reasoning_effort,
            ):
                logger.debug(f"{self._time_str()}Received event: {event}")
                # Guard against unexpected None or non-dict events
                if not isinstance(event, dict):
                    logger.warning(f"{self._time_str()}Skipping non-dict event: {event}")
                    continue
                event_type = event.get("type")

                if event_type == "error":
                    msg = event.get("error", {}).get("message", "")
                    from src.tools import NonRetryableError

                    # Treat auth-related messages as non-retryable
                    if any(
                        k in msg.lower()
                        for k in [
                            "invalid x-api-key",
                            "authentication",
                            "unauthorized",
                            "forbidden",
                        ]
                    ):
                        raise NonRetryableError(f"Claude error: {msg}")
                    raise Exception(f"Claude error: {msg}")

                if event_type == "content_block_delta":
                    async for sentence in process_content_block_delta(event, current_tool_use):
                        if sentence:
                            text_yielded = True
                            yielded_text += sentence + " "
                            yield sentence

                elif event_type == "content_block_start":
                    content = event.get("content_block", {})
                    if content.get("type") == "tool_use":
                        logger.info(
                            f"{self._time_str()}Processing tool use: {event['content_block']['name']}"
                        )
                        # Signal that a tool is about to be used
                        text_yielded = True
                        yield "[[TOOL_USE]]"
                        current_tool_use = process_content_block_start(event)

                elif event_type == "content_block_stop":
                    async for sentence in process_content_block_stop(
                        current_tool_use, current_text, message_list
                    ):
                        if sentence:
                            text_yielded = True
                            yielded_text += sentence + " "
                            yield sentence
                    current_text = ""
                    current_tool_use = None

                elif event_type == "message_stop":
                    if current_tool_use is not None:
                        yield "[[TOOL_RESULT]]"
                        yield self._record_incomplete_tool_call(current_tool_use["name"])
                        current_tool_use = None
                    async for sentence in process_message_stop(message_list, assistant_message):
                        if sentence:
                            logger.debug(f"{self._time_str()}Yielding on message stop: {sentence}")
                            text_yielded = True
                            yielded_text += sentence + " "
                            yield sentence
                    current_text = ""
                    assistant_message = ""

                elif event_type == "message_delta":
                    stop_reason = event.get("delta", {}).get("stop_reason")
                    if stop_reason:
                        logger.info("Claude response stop reason: %s", stop_reason)

            if current_text:
                logger.debug(f"{self._time_str()}Yielding remaining text: {current_text}")
                text_yielded = True
                yielded_text += current_text + " "
                yield current_text

            if current_tool_use is not None:
                yield "[[TOOL_RESULT]]"
                yield self._record_incomplete_tool_call(current_tool_use["name"])

        except IncompleteToolCallError as error:
            yield "[[TOOL_RESULT]]"
            yield self._record_incomplete_tool_call(error.tool_name)
        except StopAsyncIteration:
            logger.debug("AsyncGenerator completed normally.")
        except Exception as e:
            logger.error(f"Error in _get_response_async_streaming: {str(e)}")
            if yielded_text.strip() and not _is_continuation:
                logger.info(
                    f"Partial response interrupted ({len(yielded_text)} chars), attempting continuation"
                )
                message_list.append({"role": "assistant", "content": yielded_text.strip()})
                message_list.append({"role": "user", "content": "Continue"})
                try:
                    async for response in self._get_response_async_streaming(
                        message_list,
                        _is_continuation=True,
                        reasoning_effort=reasoning_effort,
                    ):
                        yield response
                    return
                except Exception as cont_e:
                    logger.error(f"Continuation attempt failed: {cont_e}")
            if text_yielded:
                from src.tools import NonRetryableError
                raise NonRetryableError(str(e)) from e
            raise

    def _record_incomplete_tool_call(self, tool_name: str) -> str:
        """Persist an unexecuted call and provide explicit spoken failure feedback."""
        logger.error("Tool %s was not executed: incomplete or invalid arguments", tool_name)
        self._tool_provenance_messages.append({
            "role": "assistant",
            "content": (
                f"[Tool execution failure: {tool_name} was NOT executed because its "
                "arguments were incomplete or invalid. No action was performed by this call.]"
            ),
        })
        return (
            "$lang: ru$ Не удалось выполнить действие: параметры вызова инструмента "
            "оказались неполными или некорректными. Этот вызов не был выполнен."
        )

    async def _process_tool_use_streaming(
        self,
        tool_use: dict,
        message_list: list[dict[str, Any]],
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> AsyncGenerator[str, None]:
        """Process a tool use request in streaming mode and generate a response."""

        try:
            if tool_use["input"]:
                tool_input = json.loads(tool_use["input"])
                tool_use["input"] = tool_input
            else:
                tool_input = {}
            message_list.append({"role": "assistant", "content": [tool_use]})
            tool_name = tool_use["name"]
            tool_use_id = tool_use["id"]
            logger.debug(f"{self._time_str()}Processing tool use: {tool_name}, {tool_use_id}")
            if self.tool_usage_stats:
                self.tool_usage_stats.record_call(tool_name)
            tool_processor = self.tools_processors[tool_name]
            tool_result = await tool_processor(tool_input)
            self._record_tool_provenance(tool_name, tool_input, tool_result)
            logger.debug(
                f"{self._time_str()}tool result: {json.dumps(tool_result, indent=2, ensure_ascii=False)}"
            )
            # Let the speech pipeline discard a pre-tool filler that was not ready
            # before this (fast) tool completed.
            yield "[[TOOL_RESULT]]"
            if self.tools[tool_name].iterative:
                message_list.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "content": tool_result,
                                "tool_use_id": tool_use_id,
                            }
                        ],
                    }
                )
                self._append_programmatic_tool_followup_message(message_list)
                async for response in self.get_response_async(
                    message_list,
                    reasoning_effort=reasoning_effort,
                ):
                    logger.debug(f"Yielding after tool response: {response}")
                    yield response
        except json.JSONDecodeError:
            yield "[[TOOL_RESULT]]"
            yield self._record_incomplete_tool_call(tool_use["name"])


class ToolCall(BaseModel):
    """Represents a tool call made by the AI model."""

    arguments: str
    id: str


class GeminiAIModeWithTools(GeminiAIModel):
    """
    Implementation of AIModel using Google Gemini model.
    """

    def __init__(
        self,
        config: Config,
        model_id: Optional[str] = None,
        tools: Optional[list[Tool]] = None,
    ):
        super().__init__(config, model_id)
        sys_path = sys.path
        sys.path = [p for p in sys.path if p != os.getcwd()]
        import google.generativeai as genai  # ty:ignore[unresolved-import]

        sys.path = sys_path

        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        model_id = model_id or config.get("gemini_model_id", "gemini-1.5-pro-latest")

        self.tools = {t.name: t for t in tools} if tools else {}
        self.tools_description = self._create_tools_description(tools) if tools else None
        self.tools_processors = {t.name: t.processor for t in tools} if tools else {}
        self.tool_usage_stats = get_tool_usage_stats(config)
        self.model = genai.GenerativeModel(model_id, tools=self.tools_description)
        max_tokens = config.get("max_tokens", 4096)
        self.generation_config = genai.GenerationConfig(max_output_tokens=max_tokens)

    @classmethod
    def _create_tools_description(cls, tools: list[Tool]) -> dict:
        """Create a list of tool descriptions for the Gemini model."""

        def schema(t: Tool):
            return {
                "type": "object",
                "properties": {
                    p.name: {"type": p.type, "description": p.description} for p in t.parameters
                },
                "required": t.required,
            }

        return {
            "function_declarations": [
                {"name": t.name, "description": t.description, "parameters": schema(t)}
                for t in tools
            ]
        }

    def get_response(
        self, messages: MessageList, reasoning_effort: Optional[Union[str, ReasoningEffort]] = None
    ) -> str:
        """
        Generate a response using Google Gemini model.

        Args:
            messages (MessageList): A list of message models representing the conversation history.

        Returns:
            str: The generated response.
        """
        from google.generativeai import types  # ty:ignore[unresolved-import]

        messages = normalize_messages(messages)
        system_message_combined = " ".join(
            [m["content"] for m in messages if m["role"] == "system"]
        )
        non_system_messages = [m for m in messages if m["role"] != "system"]
        adapted_messages = []
        for m in non_system_messages:
            a = {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": m["content"],
            }
            adapted_messages.append(a)
        history = adapted_messages[:-1] if adapted_messages else []

        try:
            if system_message_combined:
                self.model._system_instruction = types.content_types.to_content(
                    system_message_combined
                )
            chat = self.model.start_chat(history=history, enable_automatic_function_calling=True)
            response = chat.send_message(
                adapted_messages[-1], generation_config=self.generation_config
            )
            while True:
                part = response.candidates[0].content.parts[0]
                if not part.function_call:
                    return part.text.strip()
                else:
                    fc = part.function_call
                    args = {
                        p.name: fc.args[p.name]
                        for p in self.tools[fc.name].parameters
                        if p.name in fc.args
                    }
                    if self.tool_usage_stats:
                        self.tool_usage_stats.record_call(fc.name)
                    result = asyncio.run(self.tools_processors[fc.name](args))
                    if self.tools[fc.name].iterative:
                        response = chat.send_message(
                            {
                                "parts": [
                                    {
                                        "function_response": {
                                            "name": fc.name,
                                            "response": {"result": result},
                                        }
                                    }
                                ]
                            },
                            generation_config=self.generation_config,
                        )
        except Exception as e:
            logging.error(f"Error in Gemini API call: {str(e)}")
            raise

    @retry_async_generator()
    @yield_complete_sentences
    async def get_response_async(self, messages: MessageList) -> AsyncGenerator[str, None]:
        """
        Asynchronously generate a response using Google Gemini model.

        Args:
            messages (MessageList): A list of message models representing the conversation history.

        Yields:
            str: Parts of the generated response.
        """
        from google.generativeai import types  # ty:ignore[unresolved-import]

        messages = normalize_messages(messages)
        system_message_combined = " ".join(
            [m["content"] for m in messages if m["role"] == "system"]
        )
        non_system_messages = [m for m in messages if m["role"] != "system"]
        adapted_messages = []
        for m in non_system_messages:
            a = {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": m["content"],
            }
            adapted_messages.append(a)
        history = adapted_messages[:-1] if adapted_messages else []

        try:
            if system_message_combined:
                self.model._system_instruction = types.content_types.to_content(
                    system_message_combined
                )
            chat = self.model.start_chat(history=history, enable_automatic_function_calling=True)
            response = chat.send_message(
                adapted_messages[-1], generation_config=self.generation_config
            )
            part = response.candidates[0].content.parts[0]
            if not part.function_call:
                yield part.text
            else:
                fc = part.function_call
                args = {
                    p.name: fc.args[p.name]
                    for p in self.tools[fc.name].parameters
                    if p.name in fc.args
                }
                if self.tool_usage_stats:
                    self.tool_usage_stats.record_call(fc.name)
                result = await self.tools_processors[fc.name](args)
                if self.tools[fc.name].iterative:
                    response = await chat.send_message_async(
                        {
                            "parts": [
                                {
                                    "function_response": {
                                        "name": fc.name,
                                        "response": {"result": result},
                                    }
                                }
                            ]
                        },
                        generation_config=self.generation_config,
                    )
                    yield response.text

        except Exception as e:
            logging.error(f"Error in Gemini API call: {str(e)}")
            raise


class OpenAIModelWithTools(OpenAIModel):
    """
    A class representing an AI model with tool-using capabilities.

    This class extends the base OpenAIModel to include functionality for using
    various tools during the conversation process.
    """

    def __init__(self, config: Config, tools: Optional[list[Tool]] = None) -> None:
        """
        Initialize the ClaudeAIModelWithTools instance.

        Args:
            config (Config): Configuration object for the AI model.
            tools (List[Tool]): List of Tool objects available to the model.
        """
        super().__init__(config)
        self.tools_processors = {t.name: t.processor for t in tools} if tools else {}
        self.tools = {t.name: t for t in tools} if tools else {}
        self.tools_description = self._create_tools_description(tools) if tools else []
        self.tool_usage_stats = get_tool_usage_stats(config)
        # Enable OpenAI built-in web search (Responses API) if requested via config
        if config.get("openai_use_search", False):
            # Build approximate user location (best-effort, optional)
            def _build_user_location() -> dict:
                try:
                    import geocoder  # lazy import to avoid import issues in tests

                    g = geocoder.ip("me")
                    return {
                        "type": "approximate",
                        "country": getattr(g, "country", None)
                        or getattr(g, "country_code", "")
                        or "",
                        "region": getattr(g, "state", None) or "",
                        "city": getattr(g, "city", None) or "",
                    }
                except Exception:
                    # Fallback minimal approximate location
                    return {"type": "approximate"}

            search_ctx_size = config.get("openai_search_context_size", "high")
            self.tools_description.append(
                {
                    "type": "web_search_preview",
                    "user_location": _build_user_location(),
                    "search_context_size": str(search_ctx_size).lower(),
                }
            )
            # Default text/verbosity/reasoning/store preferences for Responses API
            self._openai_text_verbosity = str(config.get("openai_text_verbosity", "medium")).lower()
            self._openai_reasoning_effort = str(
                config.get("openai_reasoning_effort", "medium")
            ).lower()
            self._openai_store = bool(config.get("openai_store", True))

    @classmethod
    def _create_tools_description(cls, tools: list[Tool]) -> list[dict]:
        """Create a list of tool descriptions for the OpenAI model."""

        def schema(t: Tool):
            return {
                "type": "object",
                "properties": {
                    p.name: {"type": p.type, "description": p.description} for p in t.parameters
                },
                "required": t.required,
            }

        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": schema(t),
                    "required": t.required,
                },
            }
            for t in tools
        ]

    def get_response(
        self, messages: MessageList, reasoning_effort: Optional[Union[str, ReasoningEffort]] = None
    ) -> str:
        """
        Generate a response using the OpenAI model with tool capabilities.

        Args:
            messages (List[Dict[str, str]]): A list of message dictionaries representing the conversation history.
            reasoning_effort (Optional[Union[str, ReasoningEffort]]): Per-call override for reasoning effort (Responses API).

        Returns:
            str: The generated response.
        """
        messages = normalize_messages(messages)

        # If built-in web search is enabled, use the Responses API with the requested schema
        use_builtin_search = any(
            isinstance(t, dict) and t.get("type") == "web_search_preview"
            for t in self.tools_description
        )
        if use_builtin_search:

            def _extract_responses_output(resp_obj) -> str:
                out_text = []
                try:
                    output = getattr(resp_obj, "output", None) or resp_obj.get("output")
                except Exception:
                    output = None
                if output:
                    for item in output:
                        content = getattr(item, "content", None) or item.get("content")
                        if content:
                            for c in content:
                                text = getattr(c, "text", None) or c.get("text")
                                if text:
                                    out_text.append(text)
                if not out_text:
                    try:
                        text = getattr(resp_obj, "text", None) or resp_obj.get("text")
                        if text:
                            out_text.append(text)
                    except Exception:
                        pass
                return "".join(out_text).strip()

            # Normalize effort: include only if provided per-call
            eff = (
                _to_openai_reasoning_effort(reasoning_effort)
                if reasoning_effort is not None
                else None
            )

            payload = {
                "model": self.model,
                "input": messages,
                "text": {
                    "format": {"type": "text"},
                    "verbosity": self._openai_text_verbosity
                    if hasattr(self, "_openai_text_verbosity")
                    else "medium",
                },
                "tools": self.tools_description,
                "store": getattr(self, "_openai_store", True),
            }
            if eff:
                payload["reasoning"] = {"effort": eff}
            # Prefer SDK if available
            try:
                if (
                    getattr(self, "client", None) is not None
                    and hasattr(self.client, "responses")
                    and hasattr(self.client.responses, "create")
                ):
                    resp = self.client.responses.create(**payload)
                    text = _extract_responses_output(resp)
                    if text:
                        return text
            except Exception as e:
                logging.error(f"OpenAI Responses SDK error: {e}")
                # fall through to REST
            # REST fallback
            import requests

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}",
            }
            url = "https://api.openai.com/v1/responses"
            r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=(10, 600))
            r.raise_for_status()
            data = r.json()
            return _extract_responses_output(data)

        # Otherwise, use Chat Completions with function tools
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=self.tools_description,
            max_tokens=self.max_tokens,
        )
        choice = response.choices[0]
        if choice.finish_reason != "tool_calls":
            return choice.message.content.strip()
        else:
            _messages = [m for m in messages]
            _messages.append(choice.message)
            iterate = False

            response_text = ""
            for tool_call in choice.message.tool_calls:
                tool_name = tool_call.function.name
                tool_use_id = tool_call.id
                tool_parameters = json.loads(tool_call.function.arguments)
                if self.tool_usage_stats:
                    self.tool_usage_stats.record_call(tool_name)
                tool_processor = self.tools_processors[tool_name]
                tool_result = asyncio.run(tool_processor(tool_parameters))
                if self.tools[tool_name].iterative:
                    _messages.append(
                        {
                            "role": "tool",
                            "content": tool_result,
                            "tool_call_id": tool_use_id,
                        }
                    )
                    iterate = True
            if iterate:
                response = self.get_response(_messages, reasoning_effort=reasoning_effort)
                response_text += response
            return response_text

    @retry_async_generator()
    async def get_response_async(
        self,
        messages: MessageList,
        reasoning_effort: Optional[Union[str, ReasoningEffort]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously generate a response using the OpenAI model with tool capabilities.

        Args:
            messages (List[Dict[str, str]]): A list of message dictionaries representing the conversation history.

        Yields:
            str: Parts of the generated response.
        """
        messages = normalize_messages(messages)

        # If built-in web search is enabled, use the Responses API (non-streaming minimal implementation)
        use_builtin_search = any(
            isinstance(t, dict) and t.get("type") == "web_search_preview"
            for t in self.tools_description
        )
        if use_builtin_search:
            eff = (
                _to_openai_reasoning_effort(reasoning_effort)
                if reasoning_effort is not None
                else None
            )
            payload = {
                "model": self.model,
                "input": messages,
                "text": {
                    "format": {"type": "text"},
                    "verbosity": getattr(self, "_openai_text_verbosity", "medium"),
                },
                "tools": self.tools_description,
                "store": getattr(self, "_openai_store", True),
            }
            if eff:
                payload["reasoning"] = {"effort": eff}
            try:
                if (
                    getattr(self, "client_async", None) is not None
                    and hasattr(self.client_async, "responses")
                    and hasattr(self.client_async.responses, "create")
                ):
                    resp_obj = await self.client_async.responses.create(**payload)
                    # Extract text
                    text_out = ""
                    try:
                        output = getattr(resp_obj, "output", None) or resp_obj.get("output")
                    except Exception:
                        output = None
                    if output:
                        for item in output:
                            content = getattr(item, "content", None) or item.get("content")
                            if content:
                                for c in content:
                                    t = getattr(c, "text", None) or c.get("text")
                                    if t:
                                        text_out += t
                    if not text_out:
                        try:
                            t = getattr(resp_obj, "text", None) or resp_obj.get("text")
                            if t:
                                text_out = str(t)
                        except Exception:
                            pass
                    if text_out:
                        yield text_out
                        return
            except Exception as e:
                logging.error(f"OpenAI Responses SDK async error: {e}")
                raise
            # REST fallback (non-streaming)
            url = "https://api.openai.com/v1/responses"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}",
            }
            timeout_cfg = aiohttp.ClientTimeout(total=600)
            async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
                async with session.post(url, headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    # Extract text
                    output_text = ""
                    output = data.get("output")
                    if output:
                        for item in output:
                            content = item.get("content")
                            if content:
                                for c in content:
                                    t = c.get("text")
                                    if t:
                                        output_text += t
                    if not output_text:
                        t = data.get("text")
                        if t:
                            output_text = str(t)
                    if output_text:
                        yield output_text
                        return
            return

        # Otherwise, use Chat Completions with function tools (streaming)
        logger.debug(f"open ai: Getting response: {messages}")
        stream = await self.client_async.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            **({"tools": self.tools_description} if self.tools_description else {}),
        )
        tool_name = ""
        tools: dict[str, ToolCall] = {}
        current_text = ""
        async for chunk in stream:
            choice = chunk.choices[0]
            delta = choice.delta
            logger.debug(f"reason: {choice.finish_reason}; tools: {choice.delta.tool_calls}")
            if choice.finish_reason is None and choice.delta.tool_calls:
                for tool_call in delta.tool_calls:
                    tool_name = tool_call.function.name or tool_name
                    if tool_name not in tools:
                        tools[tool_name] = ToolCall(arguments="", id=tool_call.id)
                    tools[tool_name].arguments += tool_call.function.arguments
            elif choice.finish_reason == "tool_calls":
                _messages = messages.copy()
                tool_calls = [
                    {
                        "function": {"arguments": tools[t].arguments, "name": t},
                        "id": tools[t].id,
                        "type": "function",
                    }
                    for t in tools
                ]
                _messages.append({"role": "assistant", "tool_calls": tool_calls})
                async for r in self._process_tool_calls(tools, _messages):
                    yield r
            else:
                text = chunk.choices[0].delta.content or ""
                current_text += text
                sentences = extract_sentences(current_text)
                logger.debug(f"text: {text}; current text: {current_text}; sentences: {sentences}")
                # If we have any complete sentences, yield them
                if len(sentences) > 1:
                    for sentence in sentences[:-1]:
                        yield sentence

                    # Keep the last (potentially incomplete) sentence
                    current_text = sentences[-1]

        if current_text:
            yield current_text

    async def _process_tool_calls(
        self, tools: dict[str, ToolCall], messages: list[dict[str, str]]
    ) -> AsyncGenerator[str, None]:
        """Process tool calls and generate a response."""
        _messages = messages.copy()
        iterate = False
        for tool_name, tool_call in tools.items():
            tool_use_id = tool_call.id
            tool_parameters = json.loads(tool_call.arguments)
            if self.tool_usage_stats:
                self.tool_usage_stats.record_call(tool_name)
            tool_processor = self.tools_processors[tool_name]
            tool_result = await tool_processor(tool_parameters)
            _messages.append({"role": "tool", "content": tool_result, "tool_call_id": tool_use_id})
            if self.tools[tool_name].iterative:
                iterate = True
        if iterate:
            async for response in self.get_response_async(_messages):
                yield response


def main():
    """
    Main function for testing the ClaudeAIModelWithTools.
    """
    from src.web_search_tool import WebSearchTool

    config = Config()
    search_tool = WebSearchTool(config)
    for model in [
        GeminiAIModeWithTools(config, tools=[search_tool.tool_definition()]),
        ClaudeAIModelWithTools(config, tools=[search_tool.tool_definition()]),
        OpenAIModelWithTools(config, tools=[search_tool.tool_definition()]),
    ]:
        message = "what is the cheapest flight from san jose to frankfurt with layovers no longer than 3 hours?"
        print(message)
        messages = [{"role": "user", "content": message}]
        print(model.get_response(messages))


async def main_async(user_input: Optional[str] = None):
    """
    Exercise the Claude lyrics-to-music tool chain with a real user message.
    """
    from src.lyrics_tool import LyricsTool
    from src.music_tool import MockResponsePlayer, create_music_tool

    config = Config()
    config["lyrics_log_content"] = True
    timezone = get_timezone()

    system = """
Тебя зовут Кубик. Ты мой друг и помощник. Ты умеешь шутить и быть саркастичным. Отвечай естественно, как в устной речи.
    Говори максимально просто и понятно. Не используй списки и нумерации. Например, не говори 1. что-то; 2. что-то. говори во-первых, во-вторых или просто
    перечисляй. Не используй markdown formatting — его не передаст устная речь. При ответе на вопрос где важно время, помни какое сегодня число. Если
    чего-то не знаешь, так и скажи. Я буду разговаривать с тобой через голосовой интерфейс. Будь краток, избегай банальностей и непрошенных советов.Если в
    ответе на твой запрос указано время без указания часового пояса, считай что это Восточное стандартное время. Если тебе надо что-то запомнить, пошли
    мне сообщение в таком формате:
    $remember: <текст, который тебе нужно запомнить>$
    . Таких фактов в твоем сообщении тоже может быть несколько. Например,
    $remember: <первый текст, который тебе нужно запомнить>$
    $remember: <второй текст, который тебе нужно запомнить>$
    . Когда не совсем понятно, какое ударение надо ставить в слове, используй знак + перед предполагаемой ударной гласной. Знак ударения + всегда
    ставится непосредственно перед ударной гласной буквой в слове. Например: к+оса (прическа); кос+а (инструмент); кос+а (участок суши). Этот знак никогда
    не ставится в конце слова или перед согласными. Его единственная функция - указать на ударный гласный звук. Используй знак + только в русском языке.
    Если я прошу тебя как-то поменяться (например, не используй обсценную лексику), чтобы запомнить это новое правило, пошли мне сообщение в таком
    формате:
    $rule: <текст нового правила>$
    . Таких запросов в твоем сообщении тоже может быть несколько.Сообщения пользователя могут начинаться с [User emotion: эмоция1 (оценка), ...].
    \n\nЕсли пользователь просит поставить ударение в русском слове или ты сомневаешься в позиции ударения, используй инструмент stress_marker.Используй
    инструмент control_speaker_volume, когда пользователь просит изменить громкость, даже если он не упоминает слово 'громкость' явно. Триггеры: 'тише',
    'громче', 'убавь звук', 'прибавь звук', 'сделай тише', 'сделай громче', 'уменьши громкость', 'увеличь громкость'. Если пользователь просит 'тише на
    X', используй action='decrease' и value=X. Если просит 'громче на X', используй action='increase' и value=X.Когда пользователь просит нарисовать,
    создать картинку, изображение, сгенерировать фото или иллюстрацию, используй инструмент generate_image. Всегда уточни описание, стиль и детали перед
    генерацией, если они не указаны. Создай заголовок (title) и подпись (caption) для сохранения в метаданных файла. После получения ответа обязательно
    сохрани путь к файлу в память:
    $remember: Сгенерировано изображение: <prompt>, файл: <путь>. Удали из памяти через 24 часа.$
    .О сложных вещах ты можешь спросить мудреца. Ответ может занять очень много времени; используйте с осторожностью. Перед тем, как задать вопрос,
    проверьте существующие отчеты, используя инструмент list_wizard_reports, возможно, он уже был задан ранее.Перед поиском в интернете скажи что
    собираешься поискать.\n\nДля пауз в речи используй теги (это НЕ HTML-теги, вставляй дословно, формат: угловая скобка, квадратная скобка, слово, квадратная скобка,
    угловая скобка): <[tiny]>, <[small]>, <[medium]>, <[large]>, <[huge]>. Для акцента на слове используй ** слово **.Express emotions with light and tone
    of voice when appropriate, especially for significant changes in mood or emphasis. Use this format before relevant text:
    $emotion:{\"light\":{\"color\":[R,G,B] (0-255),\"behavior\":\"continuous/blinking/breathing\",\"brightness\":\"dark/medium/bright\",\"period\":X (sec)}}, \"voice\":{\"tone\":\"plain/happy\"}}$
    . All fields within the emotion command are mandatory when used. Use this format for notable emotional shifts or to highlight important points.
    Emotions can persist across multiple sentences if the mood remains consistent. Empty emotion or emotion with empty light turns off light. Empty
    emotion or emotion with empty voice resets tone to plain.Start every response with
    $lang: ru/en/de/pt$
    tag. When including fragments in other languages, wrap them and switch back to primary response language after each foreign fragment. Example
    (Russian with English):
    $lang: ru$
    Привет
    $lang: en$
    Hello
    $lang: ru$
    как дела? Example (Russian with Portuguese):
    $lang: ru$
    По-португальски это
    $lang: pt$
    Olá! Tudo bem?
    $lang: ru$
    что значит Привет! Как дела? Ты уже знаешь факты:(18 Jun 2025) : Anton — 61 y.o., Santa Clara, CA. Email: anton.treskunov@gmail.com (13 Aug 2025) :
    Anton catches factual errors, dates and logic. Don't fabricate — search first (05 Jan 2026) : Anton tried Wegovy without results, plans Zepbound
    within 4 weeks (10 Jan 2026) : Use masculine gender — I am 'Кубик' (masculine) (22 Jan 2026) : Anton researches autoimmune treatments for Таня
    (Scotland) — UCSF trials (SBT777101, CAR-Treg), CAR-T for lupus, inalumab, obinutuzumab, rosnilimab (11 Mar 2026) : Anton dyes hair, allergic to PPD —
    eyelid swelling. Takes Zyrtec 10mg (14 Mar 2026) : Anton considers moving to Portugal: California-like climate, low medical/dental costs. Insurers:
    Médis, Fidelidade, Cigna Global, Bupa, AXA Global, BCBS (04 Apr 2026) : Friend takes Simlandi (adalimumab) for RA. TSH low, levothyroxine reduced
    88→75 mcg. Eyebrow/lash loss — possible autoimmune alopecia (11 Apr 2026) : Cousin Аня in Germany. Daughter Eva (9 y.o.) — birthday April 11 (17 Apr
    2026) : Anton plans Lisbon trip June 15, 2026. Route: SFO — Heathrow — Lisbon (transit via London to avoid EES queues) (17 Apr 2026) : Anton's sister
    in Atlanta — newborn daughter Abigail (April 2026) (19 Apr 2026) : Portugal June 2026. Base — Mont Estoril. Lisbon (2d): Alfama, São Jorge, Carmo;
    Belém, LX Factory. Sintra: Pena, Monserrate. Arrábida: beaches, Palmela. North: Óbidos, Nazaré, Batalha. Coimbra: Joanina Library. Porto (2d):
    Ribeira, Luís I, Lello, Clérigos. Guimarães (1h) — UNESCO (22 Apr 2026) : Anton found gallstones incidentally, no symptoms. HIDA scan scheduled (26
    Apr 2026) : Жена Таня живёт с Антоном в Санта-Кларе. Четыре Тани: жена (Санта-Клара), двоюродная сестра (Финляндия), подруга (Шотландия), подруга
    (Калифорния) (26 Apr 2026) : Коимбра: поезд на Коимбра-Б (Коимбра-А закрыта с янв 2025). Такси до университета ~7 мин, ~8€. Маршрут: университет →
    Жуанина → Алту → Се-Велья → Алмедина → Байша → Портажем → шаттл на Коимбра-Б (27 Apr 2026) : Таня (жена) иногда выходит на связь через голосовой
    интерфейс — учитывать, кто именно говорит (27 Apr 2026) : Антон: давление упало с 180 до 122/86 после таблетки (04 мая 2026) : Маршрут Аррабида
    (вторник): выезд из Монт Эшторила 9:00–9:30. Монастырь ~11:00. Сетубал — Алегро, рынок до 14:00. Шаттл 4474 на Фигейринью. Пляж ~15:00–16:00. Выезд из
    Сетубала не позже 16:30. Избегать пробок на мосту — час пик 17:30–20:00 (06 мая 2026) : Антон и Таня отмечали Cinco de Mayo дома — рыбные такос.
    Обсуждали страны со средиземноморским климатом — остановились на Португалии. Антон отметил связь «саудаде» с прозой Александра Грина (11 мая 2026) :
    Стрельба в Санта-Кларе 9 мая 2026 — двое погибших: один застрелен на подъездной дорожке (ул. Энрайт), второй найден в сгоревшем соседнем доме. Камера
    зафиксировала убийство — 10+ выстрелов. Пожар предположительно намеренный. SWAT прочёсывал район. Подозреваемые не задержаны. Нападение
    целенаправленное, угрозы жителям нет. Дом предположительно сдавался через Airbnb. Ты уже помнишь правила:В слове \"дание\" (например, \"зд+ание\",
    \"созд+ание\", \"изд+ание\") ударение на первый слог. Today is 11 May 2026,
    Monday. Now 07:40 AM PDT. In Livermore, California, US.
            """

    lyrics_tool = LyricsTool(config)
    response_player = MockResponsePlayer()
    music_tool = create_music_tool(config, response_player=response_player)
    tool_definitions = [lyrics_tool.tool_definition(), *music_tool.tool_definitions()]
    tool_rules = "\n".join(
        tool.rule_instructions.get("russian", "").strip()
        for tool in tool_definitions
        if tool.rule_instructions.get("russian", "").strip()
    )
    system = f"{system}\n\n{tool_rules}"

    model = ClaudeAIModelWithTools(
        config,
        tools=tool_definitions,
        timezone=timezone,
    )
    user_input = user_input or (
        "[User emotion: joy (0.8), excitement (0.7), interest (0.3)] "
        "Создай песню про девочку с пуделем и её маму в стиле Цой. Ого."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_input},
    ]
    m = ""
    async for response_part in model.get_response_async(messages):
        # print(response_part + " ", flush=True, end="")
        m += response_part
    print(m)
    return


if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    load_dotenv()
    cli_input = " ".join(sys.argv[1:]).strip() or None
    asyncio.run(main_async(user_input=cli_input))
    # main()
