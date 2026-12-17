"""Checkpointed agent loop: model-selected tools, evidence validation and hard budgets."""

import asyncio
import json
from contextvars import ContextVar
from datetime import UTC, datetime
from time import monotonic

from mlops.agent.contracts import (
    LEGACY_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TERMINAL,
    AgentLimit,
    ApprovalRequired,
    CallDenied,
    CallUncertain,
    LiveDisabled,
    RateLimited,
    TaskBusy,
    TaskCancelled,
    fingerprint,
)
from mlops.agent.repository import utcnow
from mlops.core import telemetry


def initial_state(task):
    prompt = LEGACY_SYSTEM_PROMPT if task["prompt_version"] == "factcheck-v1" else SYSTEM_PROMPT
    return {
        **task["checkpoint"],
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": task["text"] or "Проверьте утверждения на прикреплённом изображении.",
            },
        ],
        "iteration": 0,
        "tool_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "active_seconds": 0.0,
        "created_at": task["created_at"].isoformat(),
        "pending_tools": [],
        "pending_index": 0,
        "seen": [],
        "discovered": [],
        "evidence": {},
        "trace": [],
    }


class AgentHarness:
    def __init__(self, settings, repository, llm, tools):
        self.settings, self.repository, self.llm, self.tools = settings, repository, llm, tools
        self.clock = ContextVar("agent_run_clock")

    async def run(self, task_id, images):
        async with self.repository.task_lock(task_id) as acquired:
            if not acquired:
                # The old broker channel may already have lost its delivery.
                # Keep a durable copy until the lock holder commits or disconnects.
                raise TaskBusy("task_busy")
            task = await self.repository.get_task(task_id)
            if not task or task["status"] in TERMINAL:
                return
            state = task["checkpoint"]
            if "messages" not in state:
                state = initial_state(task)
            # Earlier permissions authorized smaller, fixed budgets. Keep those
            # budgets for the existing task. A new task has no task-wide caps.
            limits = {}
            for key in ("llm_consent", "web_consent"):
                consent = state.get(key)
                if isinstance(consent, dict):
                    for name, value in consent.items():
                        limits[name] = min(limits.get(name, value), value)
            remaining_seconds = None
            if "max_seconds" in limits:
                created = datetime.fromisoformat(state["created_at"])
                if created.tzinfo is None:
                    created = created.replace(tzinfo=UTC)
                remaining_seconds = limits["max_seconds"] - (utcnow() - created).total_seconds()
            clock_token = self.clock.set((monotonic(), state["active_seconds"]))
            try:
                if remaining_seconds is not None and remaining_seconds <= 0:
                    raise AgentLimit("time_budget")
                async with asyncio.timeout(remaining_seconds):
                    state.pop("limit_reason", None)
                    if not await self.save(task_id, state, status="processing"):
                        return
                    if task["model_name"] and (
                        task["model_name"] != self.settings.llm_model
                        or bool(task["is_mock"]) != self.settings.llm_mock_mode
                    ):
                        raise LiveDisabled("execution_configuration_changed")
                    if (
                        state.get("search_mode", self.settings.search_mode)
                        != self.settings.search_mode
                    ):
                        raise LiveDisabled("search_configuration_changed")
                    await self.loop(task_id, images, state, limits)
            except TaskCancelled:
                return
            except ApprovalRequired:
                await self.save(task_id, state, status="awaiting_approval")
            except RateLimited as error:
                # Approval remains single-use and unconsumed. The durable outbox
                # reschedules only the task; it does not retry an already sent call.
                state["limit_reason"] = str(error)
                if await self.save(task_id, state, status="rate_limited"):
                    await self.repository.defer_task(task_id)
            except (AgentLimit, TimeoutError) as error:
                reason = str(error) if isinstance(error, AgentLimit) else "time_budget"
                telemetry.agent_limits.add(1, {"reason": reason})
                await self.finish(
                    task_id,
                    state,
                    "uncertain",
                    "Проверка остановлена: достигнут лимит агента.",
                    [],
                    reason,
                )
            except (CallUncertain, CallDenied, LiveDisabled) as error:
                await self.finish(
                    task_id,
                    state,
                    "uncertain",
                    "Проверка остановлена. Внешний вызов не повторялся автоматически.",
                    [],
                    str(error),
                )
            except Exception:
                # No untrusted arguments, provider bodies or page contents in telemetry.
                await self.finish(
                    task_id,
                    state,
                    "uncertain",
                    "Проверка завершена с ошибкой обработки.",
                    [],
                    "agent_processing_error",
                )

            finally:
                self.clock.reset(clock_token)

    async def save(self, task_id, state, **values):
        started, previous = self.clock.get()
        state["active_seconds"] = previous + monotonic() - started
        return await self.repository.save_task(
            task_id,
            checkpoint=state,
            iterations=state["iteration"],
            llm_calls=state["iteration"]
            if self.settings.llm_mock_mode
            else await self.repository.live_call_count(task_id),
            tool_calls=state["tool_count"],
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            processing_seconds=state["active_seconds"],
            **values,
        )

    async def finish(self, task_id, state, verdict, explanation, sources, error=None):
        saved = await self.save(
            task_id,
            state,
            status="completed",
            verdict=verdict,
            explanation=explanation,
            sources=sources,
            error=error,
            completed_at=utcnow(),
        )
        if not saved:
            return
        execution = "mock" if self.settings.llm_mock_mode else "live"
        telemetry.factcheck_completed.add(
            1, {"mode": "deep", "verdict": verdict, "execution": execution}
        )
        created = datetime.fromisoformat(state["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        telemetry.factcheck_duration.record(
            max(0, (utcnow() - created).total_seconds()), {"mode": "deep", "execution": execution}
        )

    async def loop(self, task_id, images, state, limits):
        while True:
            if not state["pending_tools"]:
                if "max_calls" in limits and state["iteration"] >= limits["max_calls"]:
                    raise AgentLimit("iteration_budget")
                remaining = None
                if "max_tokens" in limits:
                    remaining = (
                        limits["max_tokens"] - state["input_tokens"] - state["output_tokens"]
                    )
                    if remaining <= 0:
                        raise AgentLimit("token_budget")
                state["stage"] = "llm"
                if not await self.save(task_id, state):
                    return
                with telemetry.tracer.start_as_current_span(
                    "agent.llm", record_exception=False, set_status_on_exception=False
                ):
                    result = await self.llm.complete(
                        task_id,
                        state["iteration"],
                        state["messages"],
                        images,
                        remaining,
                        limits.get("max_output_tokens"),
                    )
                state["input_tokens"] += result["input_tokens"]
                state["output_tokens"] += result["output_tokens"]
                state["iteration"] += 1
                telemetry.agent_iterations.add(1)
                if result.get("mock"):
                    telemetry.llm_calls.add(1, {"execution": "mock"})
                    for direction in ("input", "output"):
                        telemetry.llm_tokens.add(
                            result[f"{direction}_tokens"],
                            {"direction": direction, "execution": "mock"},
                        )
                if (
                    "max_tokens" in limits
                    and state["input_tokens"] + state["output_tokens"] > limits["max_tokens"]
                ):
                    raise AgentLimit("token_budget")
                calls = result["message"].get("tool_calls") or []
                if not calls:
                    await self.finish(
                        task_id,
                        state,
                        "uncertain",
                        "Агент не представил структурированный вердикт с доказательствами.",
                        [],
                        "missing_verdict",
                    )
                    return
                ids = [call.get("id") for call in calls]
                if any(not isinstance(i, str) or not i or len(i) > 128 for i in ids) or len(
                    set(ids)
                ) != len(ids):
                    raise AgentLimit("invalid_tool_calls")
                if (
                    any(c.get("function", {}).get("name") == "submit_verdict" for c in calls)
                    and len(calls) != 1
                ):
                    raise AgentLimit("verdict_must_be_separate")
                state["messages"].append(result["message"])
                state["pending_tools"], state["pending_index"] = calls, 0
                await self.save(task_id, state)
            while state["pending_index"] < len(state["pending_tools"]):
                if "max_tools" in limits and state["tool_count"] >= limits["max_tools"]:
                    raise AgentLimit("tool_budget")
                index = state["pending_index"]
                call = state["pending_tools"][index]
                name = call.get("function", {}).get("name", "unknown")
                metric_name = (
                    name
                    if name in {"classify_text", "web_search", "read_webpage", "submit_verdict"}
                    else "unknown"
                )
                state["stage"] = metric_name
                if not await self.save(task_id, state):
                    return
                with telemetry.tracer.start_as_current_span(
                    "agent.tool",
                    attributes={"tool.name": metric_name},
                    record_exception=False,
                    set_status_on_exception=False,
                ):
                    try:
                        result = await self.tools.execute(
                            task_id, f"{state['iteration']}:{index}", call, state
                        )
                    except ApprovalRequired, RateLimited, CallDenied, LiveDisabled, TaskCancelled:
                        raise
                    except BaseException:
                        state["tool_count"] += 1
                        telemetry.agent_tools.add(1, {"tool": metric_name})
                        state["trace"].append(
                            {
                                "iteration": state["iteration"],
                                "tool": metric_name,
                                "outcome": "error",
                            }
                        )
                        raise
                telemetry.agent_tools.add(1, {"tool": metric_name})
                state["tool_count"] += 1
                state["pending_index"] += 1
                try:
                    arguments = json.loads(call["function"]["arguments"])
                    state["seen"].append(fingerprint({"name": name, "arguments": arguments}))
                except KeyError, TypeError, ValueError:
                    pass
                if name == "web_search":
                    state["discovered"].extend(
                        item["url"] for item in result.get("results", []) if "url" in item
                    )
                if name == "read_webpage" and "text" in result:
                    state["evidence"][result["url"]] = result
                    if result.get("requested_url"):
                        state["evidence"][result["requested_url"]] = result
                state["trace"].append(
                    {
                        "iteration": state["iteration"],
                        "tool": name,
                        "outcome": "error" if "error" in result else "ok",
                        **(
                            {"error": result["error"], "http_status": result.get("http_status")}
                            if "error" in result
                            else {}
                        ),
                    }
                )
                state["messages"].append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": name,
                        "content": json.dumps({"untrusted_data": result}, ensure_ascii=False),
                    }
                )
                if name == "submit_verdict" and "verdict" in result:
                    await self.finish(
                        task_id, state, result["verdict"], result["explanation"], result["sources"]
                    )
                    return
                await self.save(task_id, state)
            state["pending_tools"] = []
            state["pending_index"] = 0
            await self.save(task_id, state)
