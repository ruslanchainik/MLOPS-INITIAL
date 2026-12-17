import json
from collections.abc import Callable

import aiohttp
from pydantic import ValidationError

from mlops.agent.contracts import (
    TOOL_MODELS,
    AgentLimit,
    LiveDisabled,
    Verdict,
    fingerprint,
)
from mlops.agent.search import (
    MockReader,
    MockSearch,
    WebReader,
    WikipediaSearch,
    public_url,
)


class ToolRunner:
    def __init__(self, settings, repository, classify: Callable, search=None, reader=None):
        self.settings, self.repository, self.classify = settings, repository, classify
        self.search = search or (
            MockSearch() if settings.search_mock_mode else WikipediaSearch(settings)
        )
        self.reader = reader or (MockReader() if settings.search_mock_mode else WebReader(settings))

    async def external(self, task_id, step, name, args, operation):
        if self.settings.search_mock_mode:
            return await operation()
        if not self.settings.search_enabled:
            raise LiveDisabled("live_search_disabled")
        row = await self.repository.request_call(
            task_id,
            step,
            name,
            args,
            {
                "purpose": "Поиск источников" if name == "search" else "Чтение источника",
                "model": "none (web tool)",
                "input": args,
                "max_output_tokens": 0,
                "max_response_bytes": self.settings.webpage_max_bytes,
            },
        )
        cached = await self.repository.begin_call(row["call_id"], self.settings)
        if cached is not None:
            return cached
        try:
            result = await operation()
        except TimeoutError:
            result = {"error": "source_timeout"}
        except aiohttp.ClientResponseError as error:
            result = {"error": "source_http_error", "http_status": error.status}
        except aiohttp.ClientError, OSError:
            result = {"error": "source_unavailable"}
        except ValueError, KeyError, TypeError, AttributeError:
            result = {"error": "source_invalid_response"}
        await self.repository.complete_call(row["call_id"], result)
        return result

    async def execute(self, task_id, step, call, state):
        name = call.get("function", {}).get("name", "")
        try:
            model = TOOL_MODELS[name]
            raw = call["function"]["arguments"]
            if not isinstance(raw, str) or len(raw) > 20000:
                raise ValueError("Invalid arguments")
            args = model.model_validate(json.loads(raw))
        except KeyError, TypeError, ValueError, ValidationError:
            return {"error": "invalid_tool_arguments"}
        arguments = args.model_dump()
        digest = fingerprint({"name": name, "arguments": arguments})
        execution_id = f"{task_id}:{step}"
        cached = await self.repository.tool(execution_id, task_id, name, digest)
        if cached is not None:
            return cached
        if digest in state["seen"]:
            raise AgentLimit("repeated_tool_call")
        if name == "submit_verdict":
            result = self.validate_verdict(args, state)
        elif name == "classify_text":
            result = await self.classify(args.text)
        elif name == "web_search":
            results = await self.external(
                task_id,
                f"web:{step}",
                "search",
                arguments,
                lambda: self.search.search(args.query),
            )
            if isinstance(results, list):
                result = {
                    "results": results,
                    "untrusted": True,
                    "mock": self.settings.search_mock_mode,
                }
            else:
                result = results
        else:
            # Sources must be discovered by search; model-invented URLs are rejected.
            if args.url not in state["discovered"]:
                result = {"error": "source_not_discovered"}
            else:
                public_url(args.url)
                result = await self.external(
                    task_id, f"web:{step}", "read", arguments, lambda: self.reader.read(args.url)
                )
                if "text" in result:
                    result["requested_url"] = args.url
        await self.repository.save_tool(execution_id, result)
        return result

    def validate_verdict(self, verdict: Verdict, state):
        sources = []
        for source in verdict.sources:
            public_url(source.url)
            evidence = state["evidence"].get(source.url)
            # Supporting excerpts must exist verbatim in a page actually read.
            if evidence and source.excerpt in evidence["text"] and not evidence.get("mock"):
                sources.append(source.model_dump())
        if verdict.verdict != "uncertain" and (not sources or len(sources) != len(verdict.sources)):
            return {
                "verdict": "uncertain",
                "explanation": "Недостаточно проверенных источников для категоричного вердикта.",
                "sources": [],
            }
        if self.settings.llm_mock_mode:
            return {
                "verdict": "uncertain",
                "explanation": "Mock-режим: выполнен локальный агентный цикл. Реальная проверка утверждения и анализ изображения не проводились.",
                "sources": [],
            }
        return {"verdict": verdict.verdict, "explanation": verdict.explanation, "sources": sources}
