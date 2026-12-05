"""Track execution attempts."""

import sqlalchemy as sa
from alembic import op

revision = "0002_execution_attempts"
down_revision = "0001_telegram_outbox"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("agent_executions", sa.Column("executed_at", sa.Text()))
    op.add_column(
        "agent_executions",
        sa.Column("retries", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("agent_executions", "retries")
    op.drop_column("agent_executions", "executed_at")
