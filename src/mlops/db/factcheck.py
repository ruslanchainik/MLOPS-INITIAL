"""Additive schema: the legacy task_results contract remains unchanged."""

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID

from mlops.db import metadata

factchecks = Table(
    "factcheck_tasks",
    metadata,
    Column("task_id", UUID(as_uuid=False), primary_key=True),
    Column("text", Text, nullable=False),
    Column("mode", String(8), nullable=False),
    Column("status", String(32), nullable=False),
    Column("verdict", String(12)),
    Column("explanation", Text),
    Column("sources", JSON, nullable=False, default=list),
    Column("image_ids", JSON, nullable=False, default=list),
    Column("model_name", String),
    Column("model_version", String),
    Column("prompt_version", String),
    Column("is_mock", Integer, nullable=False, default=0),
    Column("processing_seconds", Float, nullable=False, default=0),
    Column("input_tokens", Integer, nullable=False, default=0),
    Column("output_tokens", Integer, nullable=False, default=0),
    Column("llm_calls", Integer, nullable=False, default=0),
    Column("tool_calls", Integer, nullable=False, default=0),
    Column("iterations", Integer, nullable=False, default=0),
    Column("error", String(128)),
    Column("checkpoint", JSON, nullable=False, default=dict),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("completed_at", DateTime(timezone=True)),
    CheckConstraint("mode IN ('fast', 'deep')", name="factcheck_mode"),
    CheckConstraint(
        "verdict IS NULL OR verdict IN ('true', 'false', 'uncertain')", name="factcheck_verdict"
    ),
)
Index("ix_factcheck_created_at", factchecks.c.created_at)

images = Table(
    "factcheck_images",
    metadata,
    Column("image_id", UUID(as_uuid=False), primary_key=True),
    Column("object_key", String(128), nullable=False, unique=True),
    Column("content_type", String(32), nullable=False),
    Column("size_bytes", Integer, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

external_calls = Table(
    "agent_external_calls",
    metadata,
    Column("call_id", UUID(as_uuid=False), primary_key=True),
    Column("task_id", UUID(as_uuid=False), ForeignKey("factcheck_tasks.task_id"), nullable=False),
    Column("step_key", String(128), nullable=False),
    Column("kind", String(16), nullable=False),
    Column("status", String(24), nullable=False),
    Column("fingerprint", String(64), nullable=False),
    # No key, authorization header, image bytes, or hidden reasoning in these JSON fields.
    Column("payload", JSON, nullable=False),
    Column("summary", JSON, nullable=False),
    Column("response", JSON),
    Column("reserved_tokens", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("approved_at", DateTime(timezone=True)),
    Column("started_at", DateTime(timezone=True)),
    Column("completed_at", DateTime(timezone=True)),
    UniqueConstraint("task_id", "step_key", name="uq_agent_call_step"),
)
Index("ix_agent_call_limits", external_calls.c.kind, external_calls.c.started_at)

tool_executions = Table(
    "agent_tool_executions",
    metadata,
    Column("execution_id", String(128), primary_key=True),
    Column("task_id", UUID(as_uuid=False), ForeignKey("factcheck_tasks.task_id"), nullable=False),
    Column("name", String(32), nullable=False),
    Column("fingerprint", String(64), nullable=False),
    Column("status", String(24), nullable=False),
    Column("result", JSON),
)

# Durable dispatch of submissions and each individual approval. Confirmation loss can
# duplicate a queue delivery; the task lock and call ledger make that safe.
outbox = Table(
    "agent_dispatch_outbox",
    metadata,
    Column("task_id", UUID(as_uuid=False), ForeignKey("factcheck_tasks.task_id"), primary_key=True),
    Column("generation", Integer, nullable=False, default=1),
    Column("attempts", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)
