"""The only code allowed to dispatch a real LLM request."""

import base64
import json
from copy import deepcopy

import httpx
from openai import AsyncOpenAI, RateLimitError

from mlops.agent.contracts import TOOLS, AgentLimit, CallUncertain, LiveDisabled
from mlops.agent.repository import TokenBudget
from mlops.core import telemetry


def estimate_input(payload):
    # Conservative UTF-8 byte upper bound for text + JSON/tool overhead. Vision
    # reservation is deliberately generous for normalized <=1024px images. Actual
    # gateway vision tokenization still needs an individually approved live check.
    text_bytes = len(
        json.dumps({"messages": payload["messages"], "tools": TOOLS}, ensure_ascii=False).encode()
    )
    return text_bytes + 512 + 8192 * len(payload.get("images", []))


def mock_completion(messages):
    """Deterministic tool calls exercise the harness, not a real fact verdict."""
    names = [m.get("name") for m in messages if m["role"] == "tool"]
    if "web_search" not in names:
        name, args = "web_search", {"query": "mock fact checking evidence"}
    elif "read_webpage" not in names:
        name, args = "read_webpage", {"url": "https://example.org/mock-evidence"}
    else:
        name, args = (
            "submit_verdict",
            {
                "verdict": "uncertain",
                "explanation": "Mock-режим: выполнен локальный агентный цикл. Реальная проверка утверждения и анализ изображения не проводились.",
                "sources": [],
            },
        )
    count = sum(m["role"] == "assistant" for m in messages)
    return {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"mock-{count}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
        "input_tokens": 32,
        "output_tokens": 32,
        "mock": True,
    }


class BonsaiTransport:
    def __init__(self, settings, client=None):
        self.settings = settings
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.settings.llm_api_key.get_secret_value(),
                base_url=self.settings.llm_base_url,
                max_retries=0,
                timeout=self.settings.llm_request_timeout_seconds,
                http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.close()

    async def complete(self, payload, image_data):
        messages = deepcopy(payload["messages"])
        for message in messages:
            if message["role"] == "tool":
                # name is an internal registry hint; the Chat Completions tool
                # response contract only needs role/content/tool_call_id.
                message.pop("name", None)
        if image_data:
            user = next(m for m in messages if m["role"] == "user")
            user["content"] = [{"type": "text", "text": user["content"]}] + [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64.b64encode(data).decode()}"
                    },
                }
                for data in image_data
            ]
        kwargs = {}
        if payload["thinking"]:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}
            }
        result = await self.client.chat.completions.create(
            model=payload["model"],
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=payload["max_tokens"],
            **kwargs,
        )
        if not result.choices or result.usage is None:
            raise ValueError("Missing completion or token usage")
        message = result.choices[0].message
        # Store only the tool protocol, never provider-specific hidden reasoning.
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in message.tool_calls or []
        ]
        return {
            "message": {"role": "assistant", "content": None, "tool_calls": calls},
            "input_tokens": result.usage.prompt_tokens,
            "output_tokens": result.usage.completion_tokens,
            "mock": False,
        }


class ControlledLLM:
    def __init__(self, settings, repository, transport=None, image_store=None):
        self.settings, self.repository = settings, repository
        self.transport = transport or BonsaiTransport(settings)
        self.image_store = image_store

    async def complete(
        self, task_id, iteration, messages, images, remaining_tokens=None, legacy_output_limit=None
    ):
        if self.settings.llm_mock_mode:
            return mock_completion(messages)
        if not self.settings.llm_enabled or not self.settings.llm_api_key.get_secret_value():
            raise LiveDisabled("live_llm_disabled")
        payload = {
            "model": self.settings.llm_model,
            "base_url": self.settings.llm_base_url,
            "messages": messages,
            "images": [dict(image) for image in images],
            "thinking": self.settings.llm_enable_thinking,
            "prompt_tools": TOOLS,
        }
        # Dates are not needed for immutable image identity or approval fingerprints.
        for image in payload["images"]:
            image.pop("created_at", None)
        estimated = estimate_input(payload)
        output_limit = self.settings.llm_tokens_per_minute - estimated
        if output_limit <= 0:
            raise AgentLimit("request_exceeds_tpm")
        if legacy_output_limit is not None:
            output_limit = min(output_limit, legacy_output_limit)
        if remaining_tokens is not None and estimated + output_limit > remaining_tokens:
            raise AgentLimit("token_budget")
        payload["max_tokens"] = output_limit
        row = await self.repository.request_call(
            task_id,
            f"llm:{iteration}",
            "llm",
            payload,
            {
                "purpose": f"Анализ доказательств, итерация {iteration + 1}",
                "model": payload["model"],
                "input_characters": sum(len(json.dumps(m, ensure_ascii=False)) for m in messages),
                "input_tokens_upper_bound": estimated,
                "image_count": len(images),
                "max_output_tokens": payload["max_tokens"],
                "thinking": payload["thinking"],
                "retention_notice": "Учебный шлюз хранит запросы и ответы 30 дней. Не отправляйте персональные данные и секреты.",
            },
        )
        # Load locally before consuming permission. Storage failure must not spend consent.
        if row["status"] == "approved":
            image_data = [await self.image_store.get(image) for image in images]
        else:
            image_data = []
        budget = await self.repository.begin_call(
            row["call_id"],
            self.settings,
            estimated,
            max_output_tokens=output_limit,
        )
        if not isinstance(budget, TokenBudget):
            return budget
        payload["max_tokens"] = budget.output_tokens
        telemetry.llm_calls.add(1, {"execution": "live"})
        try:
            # This await occurs exactly once after the durable in_flight commit.
            result = await self.transport.complete(payload, image_data)
            if result["input_tokens"] < 0 or result["output_tokens"] < 0:
                raise ValueError("Invalid token usage")
            await self.repository.complete_call(
                row["call_id"],
                result,
                used_tokens=result["input_tokens"] + result["output_tokens"],
            )
            telemetry.llm_tokens.add(
                result["input_tokens"], {"direction": "input", "execution": "live"}
            )
            telemetry.llm_tokens.add(
                result["output_tokens"], {"direction": "output", "execution": "live"}
            )
            return result
        except Exception as error:
            telemetry.llm_errors.add(
                1, {"error": "rate_limit" if isinstance(error, RateLimitError) else "provider"}
            )
            await self.repository.uncertain_call(row["call_id"])
            # Never include SDK exceptions or response bodies in logs/traces/results.
            raise CallUncertain("llm_call_failed_no_retry") from None
