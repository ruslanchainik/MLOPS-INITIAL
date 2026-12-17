"""Adopt the existing result table without modifying its contract."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    if not sa.inspect(op.get_bind()).has_table("task_results"):
        op.create_table(
            "task_results",
            sa.Column("task_id", postgresql.UUID(as_uuid=False), primary_key=True),
            sa.Column("text", sa.Text(), nullable=False),
            sa.Column("prediction", sa.String(), nullable=False),
            sa.Column("model_name", sa.String(), nullable=False),
            sa.Column("model_version", sa.String(), nullable=False),
            sa.Column("processing_seconds", sa.Float(), nullable=False),
            sa.Column(
                "completed_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        )


def downgrade():
    op.drop_table("task_results")
