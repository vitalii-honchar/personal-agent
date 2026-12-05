"""Create agents, conversations, and the execution outbox."""

import sqlalchemy as sa
from alembic import op

revision = "0001_telegram_outbox"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("conversation_type", sa.Text(), nullable=False),
        sa.Column("chat_id", sa.Integer()),
        sa.Column(
            "agent_execution_id",
            sa.Text(),
            sa.ForeignKey("agent_executions.id", deferrable=True, initially="DEFERRED"),
        ),
        sa.Column("started_at", sa.Text(), nullable=False),
        sa.Column("ended_at", sa.Text()),
    )
    op.create_index(
        "conversations_active_main_idx",
        "conversations",
        ["chat_id"],
        unique=True,
        sqlite_where=sa.text("conversation_type = 'main' AND ended_at IS NULL"),
    )
    op.create_table(
        "agents",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("spec", sa.Text(), nullable=False),
    )
    op.create_index("agents_name_idx", "agents", ["name"], unique=True)
    op.create_table(
        "agent_executions",
        sa.Column("sequence", sa.Integer(), primary_key=True),
        sa.Column("id", sa.Text(), nullable=False, unique=True),
        sa.Column(
            "agent_name", sa.Text(), sa.ForeignKey("agents.name"), nullable=False
        ),
        sa.Column(
            "conversation_id",
            sa.Text(),
            sa.ForeignKey("conversations.id"),
            nullable=False,
        ),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("result", sa.JSON(none_as_null=True)),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    op.create_index(
        "agent_executions_state_sequence_idx", "agent_executions", ["state", "sequence"]
    )
    op.create_index(
        "agent_executions_agent_name_idx", "agent_executions", ["agent_name"]
    )
    op.create_index(
        "agent_executions_conversation_sequence_idx",
        "agent_executions",
        ["conversation_id", "sequence"],
    )
    op.create_table(
        "messages",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column(
            "execution_id",
            sa.Text(),
            sa.ForeignKey("agent_executions.id", deferrable=True, initially="DEFERRED"),
            nullable=False,
        ),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    op.create_index("messages_execution_id_id_idx", "messages", ["execution_id", "id"])


def downgrade() -> None:
    op.execute("UPDATE conversations SET agent_execution_id = NULL")
    op.drop_table("messages")
    op.drop_table("agent_executions")
    op.drop_table("agents")
    op.drop_table("conversations")
