"""Create the messages table and conversation lookup index."""

from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "messages",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("data", sa.Text(), nullable=False),
        if_not_exists=True,
    )
    op.create_index(
        "messages_conversation_id_id_idx",
        "messages",
        ["conversation_id", "id"],
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_index("messages_conversation_id_id_idx", table_name="messages")
    op.drop_table("messages")
