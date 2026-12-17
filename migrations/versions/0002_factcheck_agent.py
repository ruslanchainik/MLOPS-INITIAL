"""Add fact-check tasks, image metadata, call ledger, checkpoints and dispatch outbox."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE IF NOT EXISTS factcheck_images (
            image_id UUID NOT NULL,
            object_key VARCHAR(128) NOT NULL,
            content_type VARCHAR(32) NOT NULL,
            size_bytes INTEGER NOT NULL,
            sha256 VARCHAR(64) NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY (image_id),
            UNIQUE (object_key)
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS factcheck_tasks (
            task_id UUID NOT NULL,
            text TEXT NOT NULL,
            mode VARCHAR(8) NOT NULL,
            status VARCHAR(32) NOT NULL,
            verdict VARCHAR(12),
            explanation TEXT,
            sources JSON NOT NULL,
            image_ids JSON NOT NULL,
            model_name VARCHAR,
            model_version VARCHAR,
            prompt_version VARCHAR,
            is_mock INTEGER NOT NULL,
            processing_seconds FLOAT NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            llm_calls INTEGER NOT NULL,
            tool_calls INTEGER NOT NULL,
            iterations INTEGER NOT NULL,
            error VARCHAR(128),
            checkpoint JSON NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            completed_at TIMESTAMP WITH TIME ZONE,
            PRIMARY KEY (task_id),
            CONSTRAINT factcheck_mode CHECK (mode IN ('fast', 'deep')),
            CONSTRAINT factcheck_verdict CHECK (verdict IS NULL OR verdict IN ('true', 'false', 'uncertain'))
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_factcheck_created_at ON factcheck_tasks (created_at)")
    op.execute("""
        CREATE TABLE IF NOT EXISTS agent_dispatch_outbox (
            task_id UUID NOT NULL,
            generation INTEGER NOT NULL,
            attempts INTEGER NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            PRIMARY KEY (task_id),
            FOREIGN KEY(task_id) REFERENCES factcheck_tasks (task_id)
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS agent_external_calls (
            call_id UUID NOT NULL,
            task_id UUID NOT NULL,
            step_key VARCHAR(128) NOT NULL,
            kind VARCHAR(16) NOT NULL,
            status VARCHAR(24) NOT NULL,
            fingerprint VARCHAR(64) NOT NULL,
            payload JSON NOT NULL,
            summary JSON NOT NULL,
            response JSON,
            reserved_tokens INTEGER NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
            approved_at TIMESTAMP WITH TIME ZONE,
            started_at TIMESTAMP WITH TIME ZONE,
            completed_at TIMESTAMP WITH TIME ZONE,
            PRIMARY KEY (call_id),
            CONSTRAINT uq_agent_call_step UNIQUE (task_id, step_key),
            FOREIGN KEY(task_id) REFERENCES factcheck_tasks (task_id)
        )
    """)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_call_limits ON agent_external_calls (kind, started_at)"
    )
    op.execute("""
        CREATE TABLE IF NOT EXISTS agent_tool_executions (
            execution_id VARCHAR(128) NOT NULL,
            task_id UUID NOT NULL,
            name VARCHAR(32) NOT NULL,
            fingerprint VARCHAR(64) NOT NULL,
            status VARCHAR(24) NOT NULL,
            result JSON,
            PRIMARY KEY (execution_id),
            FOREIGN KEY(task_id) REFERENCES factcheck_tasks (task_id)
        )
    """)


def downgrade():
    op.drop_table("agent_tool_executions")
    op.drop_table("agent_external_calls")
    op.drop_table("agent_dispatch_outbox")
    op.drop_table("factcheck_tasks")
    op.drop_table("factcheck_images")
