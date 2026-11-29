"""Create conversations and move existing Telegram messages into them."""

from datetime import UTC, datetime
from uuid import UUID, uuid7

from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

messages = sa.table(
    "messages",
    sa.column("id", sa.Text()),
    sa.column("conversation_id", sa.Text()),
)


def upgrade() -> None:
    conversations = op.create_table(
        "conversations",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("started_at", sa.Text(), nullable=False),
        sa.Column("ended_at", sa.Text()),
    )
    op.create_index(
        "conversations_active_idx",
        "conversations",
        [sa.text("(ended_at IS NULL)")],
        unique=True,
        sqlite_where=sa.text("ended_at IS NULL"),
    )

    connection = op.get_bind()
    legacy_chats = connection.execute(
        sa.select(messages.c.conversation_id, sa.func.min(messages.c.id))
        .group_by(messages.c.conversation_id)
    ).all()
    migrated_at = datetime.now(UTC)
    # Preserve separate histories if the authorized Telegram chat changed.
    ended_at = migrated_at.isoformat() if len(legacy_chats) > 1 else None
    for chat_id, first_message_id in legacy_chats:
        conversation_id = str(uuid7())
        first_message = UUID(first_message_id)
        started_at = (
            datetime.fromtimestamp(first_message.time / 1000, UTC)
            if first_message.version == 7
            else migrated_at
        )
        connection.execute(
            conversations.insert().values(
                id=conversation_id,
                started_at=started_at.isoformat(),
                ended_at=ended_at,
            )
        )
        connection.execute(
            messages.update()
            .where(messages.c.conversation_id == chat_id)
            .values(conversation_id=conversation_id)
        )

    with op.batch_alter_table("messages") as batch:
        batch.create_foreign_key(
            "messages_conversation_id_fk", "conversations", ["conversation_id"], ["id"]
        )


def downgrade() -> None:
    connection = op.get_bind()
    if connection.execute(sa.select(messages.c.id).limit(1)).first() is not None:
        raise RuntimeError("Cannot restore the original Telegram chat IDs for saved messages.")

    with op.batch_alter_table("messages") as batch:
        batch.drop_constraint("messages_conversation_id_fk", type_="foreignkey")
    op.drop_table("conversations")
