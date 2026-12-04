"""Durable checkpoints and single-use call permissions, shared by every worker."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mlops.agent.contracts import (
    TERMINAL,
    AgentLimit,
    ApprovalRequired,
    CallDenied,
    CallUncertain,
    RateLimited,
    TaskCancelled,
    fingerprint,
)
from mlops.db.factcheck import external_calls, factchecks, outbox, tool_executions

_locks: dict[str, asyncio.Lock] = {}
GLOBAL_RATE_LOCK = 780217402


@dataclass(frozen=True)
class TokenBudget:
    output_tokens: int


def utcnow():
    return datetime.now(UTC)


def insert_once(connection, table):
    if connection.dialect.name == "postgresql":
        return pg_insert(table).on_conflict_do_nothing()
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    return sqlite_insert(table).on_conflict_do_nothing()


class Repository:
    def __init__(self, engine):
        self.engine = engine

    @asynccontextmanager
    async def task_lock(self, task_id, *, dispatch=False):
        # Session advisory locks survive transaction commits, but release on connection loss.
        async with self.engine.connect() as connection:
            if connection.dialect.name == "postgresql":
                key = int(task_id.replace("-", "")[:15], 16)
                if dispatch:
                    key += 1 << 60
                acquired = await connection.scalar(
                    text("SELECT pg_try_advisory_lock(:k)"), {"k": key}
                )
                await connection.commit()
                try:
                    yield bool(acquired)
                finally:
                    if acquired:
                        await asyncio.shield(
                            connection.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
                        )
                        await connection.commit()
            else:  # SQLite is used only by offline tests.
                lock = _locks.setdefault(
                    ("dispatch:" if dispatch else "") + task_id, asyncio.Lock()
                )
                async with lock:
                    yield True

    async def get_task(self, task_id):
        async with self.engine.connect() as c:
            return (
                (await c.execute(select(factchecks).where(factchecks.c.task_id == task_id)))
                .mappings()
                .first()
            )

    async def save_task(self, task_id, **values):
        async with self.engine.begin() as c:
            result = await c.execute(
                update(factchecks)
                .where(factchecks.c.task_id == task_id, factchecks.c.status.not_in(TERMINAL))
                .values(**values)
            )
            if result.rowcount and values.get("status") in TERMINAL:
                await self.revoke_unspent(c, task_id)
            return bool(result.rowcount)

    async def lock_task_row(self, c, task_id):
        if c.dialect.name == "sqlite":
            # SQLite has no row locks. Serialize these short write transactions.
            await c.execute(text("BEGIN IMMEDIATE"))
        return (
            (
                await c.execute(
                    select(factchecks).where(factchecks.c.task_id == task_id).with_for_update()
                )
            )
            .mappings()
            .one_or_none()
        )

    async def cancel_task(self, task_id):
        async with self.engine.begin() as c:
            task = await self.lock_task_row(c, task_id)
            if task is None:
                return None
            if task["mode"] != "deep":
                raise ValueError("Only Deep tasks can be stopped")
            if task["status"] in TERMINAL:
                return task["status"]
            await c.execute(
                update(factchecks)
                .where(factchecks.c.task_id == task_id)
                .values(
                    status="cancelled",
                    error="cancelled_by_user",
                    completed_at=utcnow(),
                )
            )
            await self.revoke_unspent(c, task_id)
            return "cancelled"

    async def revoke_unspent(self, c, task_id):
        await c.execute(
            update(external_calls)
            .where(
                external_calls.c.task_id == task_id,
                external_calls.c.status.in_(["pending", "approved"]),
            )
            .values(status="cancelled")
        )
        await c.execute(delete(outbox).where(outbox.c.task_id == task_id))

    async def defer_task(self, task_id):
        async with self.engine.begin() as c:
            row = await self.lock_task_row(c, task_id)
            if row and row["status"] == "rate_limited":
                await self.enqueue(c, task_id)

    async def fail_task(self, task_id):
        async with self.engine.begin() as c:
            await c.execute(
                update(factchecks)
                .where(
                    factchecks.c.task_id == task_id,
                    factchecks.c.status.not_in(TERMINAL),
                )
                .values(status="failed", error="agent_delivery_error", completed_at=utcnow())
            )

    async def enqueue(self, c, task_id):
        await c.execute(insert_once(c, outbox).values(task_id=task_id))
        # An approval arriving during a publisher confirm cannot be removed by the old dispatcher.
        await c.execute(
            update(outbox)
            .where(outbox.c.task_id == task_id)
            .values(generation=outbox.c.generation + 1)
        )

    async def dispatches(self):
        async with self.engine.connect() as c:
            return (
                (await c.execute(select(outbox).order_by(outbox.c.created_at).limit(20)))
                .mappings()
                .all()
            )

    async def dispatched(self, task_id, generation):
        async with self.engine.begin() as c:
            await c.execute(
                delete(outbox).where(outbox.c.task_id == task_id, outbox.c.generation == generation)
            )

    async def dispatch_task(self, task_id, publisher, *, shed_load=False):
        from mlops.messaging import AgentTaskMessage
        from mlops.producer.publisher import PublishUncertain, QueueOverloaded, UnroutableTask

        async with self.task_lock(task_id, dispatch=True) as acquired:
            if not acquired:
                # Another publisher owns this durable dispatch.
                return
            async with self.engine.begin() as c:
                row = (
                    (await c.execute(select(outbox).where(outbox.c.task_id == task_id)))
                    .mappings()
                    .first()
                )
                if not row:
                    return
                attempts = row["attempts"] + 1
                await c.execute(
                    update(outbox).where(outbox.c.task_id == task_id).values(attempts=attempts)
                )
            try:
                await publisher.publish_once(AgentTaskMessage(task_id))
            except QueueOverloaded, UnroutableTask:
                if attempts == 1 and shed_load:
                    async with self.engine.begin() as c:
                        await c.execute(
                            update(factchecks)
                            .where(
                                factchecks.c.task_id == task_id,
                                factchecks.c.status.not_in(TERMINAL),
                            )
                            .values(status="rejected", error="queue_rejected")
                        )
                        await c.execute(delete(outbox).where(outbox.c.task_id == task_id))
                    raise
                # A previous publisher may have delivered before losing its confirm.
                # A later NACK cannot prove that the original task was rejected.
                raise PublishUncertain("Previous dispatch outcome unknown") from None
            await self.dispatched(task_id, row["generation"])

    async def live_call_count(self, task_id):
        async with self.engine.connect() as c:
            return await c.scalar(
                select(func.count())
                .select_from(external_calls)
                .where(
                    external_calls.c.task_id == task_id,
                    external_calls.c.kind == "llm",
                    external_calls.c.started_at.is_not(None),
                )
            )

    async def request_call(self, task_id, step_key, kind, payload, summary):
        digest = fingerprint(payload)
        async with self.engine.begin() as c:
            task = await self.lock_task_row(c, task_id)
            if not task or task["status"] in TERMINAL:
                raise TaskCancelled()
            checkpoint = task["checkpoint"]
            consent_key = {
                "llm": "llm_consent",
                "search": "web_consent",
                "read": "web_consent",
            }.get(kind)
            consent = checkpoint.get(consent_key) if consent_key else None
            if (
                kind == "llm"
                and isinstance(consent, dict)
                and payload["max_tokens"] > consent.get("max_output_tokens", payload["max_tokens"])
            ):
                raise AgentLimit("output_budget_changed")
            await c.execute(
                insert_once(c, external_calls).values(
                    call_id=str(uuid4()),
                    task_id=task_id,
                    step_key=step_key,
                    kind=kind,
                    status="approved" if consent else "pending",
                    approved_at=task["created_at"] if consent else None,
                    fingerprint=digest,
                    payload=payload,
                    summary=summary,
                )
            )
            row = (
                (
                    await c.execute(
                        select(external_calls).where(
                            external_calls.c.task_id == task_id,
                            external_calls.c.step_key == step_key,
                        )
                    )
                )
                .mappings()
                .one()
            )
        if row["fingerprint"] != digest:
            raise CallUncertain("request_changed_after_approval")
        return dict(row)

    async def decide(self, call_id, approve):
        async with self.engine.begin() as c:
            row = (
                (await c.execute(select(external_calls).where(external_calls.c.call_id == call_id)))
                .mappings()
                .first()
            )
            if not row:
                return None
            task = await self.lock_task_row(c, row["task_id"])
            if task["status"] in TERMINAL:
                raise ValueError("Task is already closed")
            status = "approved" if approve else "denied"
            changed = await c.execute(
                update(external_calls)
                .where(
                    external_calls.c.call_id == call_id,
                    external_calls.c.status == "pending",
                )
                .values(status=status, approved_at=utcnow())
            )
            if changed.rowcount:
                await self.enqueue(c, row["task_id"])
            elif row["status"] != status:
                raise ValueError("Permission was already consumed or decided")
            return row["task_id"]

    async def begin_call(self, call_id, settings, reserved_tokens=0, *, max_output_tokens=None):
        # All workers use the SAME PostgreSQL lock and ledger. Reservations are made
        # before dispatch and conservatively retained for the rolling minute.
        budget = None
        async with _locks.setdefault("rate", asyncio.Lock()), self.engine.begin() as c:
            if c.dialect.name == "postgresql":
                await c.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": GLOBAL_RATE_LOCK})
            task_id = await c.scalar(
                select(external_calls.c.task_id).where(external_calls.c.call_id == call_id)
            )
            task = await self.lock_task_row(c, task_id)
            if not task or task["status"] in TERMINAL:
                raise TaskCancelled()
            now = (
                await c.scalar(select(func.clock_timestamp()))
                if c.dialect.name == "postgresql"
                else utcnow()
            )
            row = (
                (await c.execute(select(external_calls).where(external_calls.c.call_id == call_id)))
                .mappings()
                .one()
            )
            if row["status"] == "completed":
                return row["response"]
            if row["status"] == "pending":
                raise ApprovalRequired(call_id)
            if row["status"] == "denied":
                raise CallDenied("call_denied")
            if row["status"] != "approved":
                raise CallUncertain("previous_call_outcome_unknown")
            if row["kind"] == "llm":
                active = await c.scalar(
                    select(func.count())
                    .select_from(external_calls)
                    .where(
                        external_calls.c.kind == "llm",
                        external_calls.c.status.in_(["in_flight", "unknown"]),
                    )
                )
                since = now - timedelta(seconds=60)
                requests, tokens = (
                    await c.execute(
                        select(
                            func.count().filter(external_calls.c.started_at >= since),
                            func.coalesce(
                                func.sum(external_calls.c.reserved_tokens).filter(
                                    or_(
                                        external_calls.c.started_at >= since,
                                        and_(
                                            external_calls.c.completed_at.is_not(None),
                                            external_calls.c.completed_at >= since,
                                        ),
                                        external_calls.c.status.in_(["in_flight", "unknown"]),
                                    )
                                ),
                                0,
                            ),
                        ).where(external_calls.c.kind == "llm")
                    )
                ).one()
                if active >= settings.llm_max_concurrent_requests:
                    raise RateLimited("concurrency_limit")
                if requests >= settings.llm_requests_per_minute:
                    raise RateLimited("requests_per_minute")
                available = settings.llm_tokens_per_minute - tokens - reserved_tokens
                if max_output_tokens is not None:
                    if available <= 0:
                        raise RateLimited("tokens_per_minute")
                    # Preserve headroom while another concurrent request could be admitted.
                    open_slots = settings.llm_max_concurrent_requests - active
                    output_tokens = min(max_output_tokens, max(1, available // open_slots))
                    reserved_tokens += output_tokens
                    budget = TokenBudget(output_tokens)
                elif available < 0:
                    raise RateLimited("tokens_per_minute")
            await c.execute(
                update(external_calls)
                .where(external_calls.c.call_id == call_id)
                .values(
                    status="in_flight",
                    started_at=now,
                    reserved_tokens=reserved_tokens,
                )
            )
        return budget

    async def complete_call(self, call_id, response, *, used_tokens=None):
        async with self.engine.begin() as c:
            if used_tokens is not None and c.dialect.name == "postgresql":
                await c.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": GLOBAL_RATE_LOCK})
            completed = func.clock_timestamp() if c.dialect.name == "postgresql" else utcnow()
            token_values = {"reserved_tokens": used_tokens} if used_tokens is not None else {}
            await c.execute(
                update(external_calls)
                .where(external_calls.c.call_id == call_id)
                .values(
                    status="completed",
                    response=response,
                    completed_at=completed,
                    **token_values,
                )
            )

    async def uncertain_call(self, call_id):
        async with self.engine.begin() as c:
            await c.execute(
                update(external_calls)
                .where(external_calls.c.call_id == call_id)
                .values(status="unknown")
            )

    async def pending(self, task_id):
        async with self.engine.connect() as c:
            return (
                (
                    await c.execute(
                        select(
                            external_calls.c.call_id,
                            external_calls.c.kind,
                            external_calls.c.status,
                            external_calls.c.summary,
                        )
                        .where(
                            external_calls.c.task_id == task_id,
                            external_calls.c.status.in_(
                                ["pending", "approved", "in_flight", "unknown"]
                            ),
                        )
                        .order_by(external_calls.c.created_at)
                    )
                )
                .mappings()
                .all()
            )

    async def tool(self, execution_id, task_id, name, digest):
        async with self.engine.begin() as c:
            await c.execute(
                insert_once(c, tool_executions).values(
                    execution_id=execution_id,
                    task_id=task_id,
                    name=name,
                    fingerprint=digest,
                    status="pending",
                )
            )
            row = (
                (
                    await c.execute(
                        select(tool_executions).where(
                            tool_executions.c.execution_id == execution_id
                        )
                    )
                )
                .mappings()
                .one()
            )
            if row["fingerprint"] != digest:
                raise CallUncertain("tool_arguments_changed")
            return row["result"] if row["status"] == "completed" else None

    async def save_tool(self, execution_id, result):
        async with self.engine.begin() as c:
            await c.execute(
                update(tool_executions)
                .where(tool_executions.c.execution_id == execution_id)
                .values(status="completed", result=result)
            )
