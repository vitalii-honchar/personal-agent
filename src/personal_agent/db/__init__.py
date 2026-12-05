from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from sqlite3 import LEGACY_TRANSACTION_CONTROL

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    JSON,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    event,
)
from sqlalchemy.engine import URL, Connection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

metadata = MetaData()

conversations = Table(
    "conversations",
    metadata,
    Column("id", Text, primary_key=True),
    Column("conversation_type", Text, nullable=False),
    Column("chat_id", Integer),
    Column(
        "agent_execution_id",
        Text,
        ForeignKey("agent_executions.id", deferrable=True, initially="DEFERRED"),
    ),
    Column("started_at", Text, nullable=False),
    Column("ended_at", Text),
)
active_main_conversation = (conversations.c.conversation_type == "main") & (
    conversations.c.ended_at.is_(None)
)
Index(
    "conversations_active_main_idx",
    conversations.c.chat_id,
    unique=True,
    sqlite_where=active_main_conversation,
)

agents = Table(
    "agents",
    metadata,
    Column("id", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("spec", Text, nullable=False),
)

Index("agents_name_idx", agents.c.name, unique=True)

agent_executions = Table(
    "agent_executions",
    metadata,
    Column("sequence", Integer, primary_key=True),
    Column("id", Text, nullable=False, unique=True),
    Column("agent_name", Text, ForeignKey("agents.name"), nullable=False),
    Column("conversation_id", Text, ForeignKey("conversations.id"), nullable=False),
    Column("state", Text, nullable=False),
    Column("result", JSON(none_as_null=True)),
    Column("created_at", Text, nullable=False),
    Column("executed_at", Text),
    Column("retries", Integer, nullable=False, server_default="0"),
)
Index(
    "agent_executions_state_sequence_idx",
    agent_executions.c.state,
    agent_executions.c.sequence,
)
Index("agent_executions_agent_name_idx", agent_executions.c.agent_name)
Index(
    "agent_executions_conversation_sequence_idx",
    agent_executions.c.conversation_id,
    agent_executions.c.sequence,
)

messages = Table(
    "messages",
    metadata,
    Column("id", Text, primary_key=True),
    Column(
        "execution_id",
        Text,
        ForeignKey("agent_executions.id", deferrable=True, initially="DEFERRED"),
        nullable=False,
    ),
    Column("payload", JSON, nullable=False),
    Column("created_at", Text, nullable=False),
)
Index("messages_execution_id_id_idx", messages.c.execution_id, messages.c.id)


@asynccontextmanager
async def init_db(path: str | Path) -> AsyncGenerator[AsyncEngine]:
    engine = create_db_engine(path)
    try:
        await upgrade_database(engine)
        yield engine
    finally:
        await engine.dispose()


def create_db_engine(path: str | Path) -> AsyncEngine:
    db_engine = create_async_engine(
        URL.create("sqlite+aiosqlite", database=str(path)),
        poolclass=AsyncAdaptedQueuePool,
        pool_size=1,
        max_overflow=0,
        connect_args={
            "autocommit": LEGACY_TRANSACTION_CONTROL,
            "check_same_thread": False,
            "timeout": 5.0,
        },
    )

    @event.listens_for(db_engine.sync_engine, "connect")
    def configure_sqlite(connection, _connection_record) -> None:
        # Apply the pragmas before SQLAlchemy starts a transaction.
        connection.isolation_level = None
        with closing(connection.cursor()) as cursor:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")

    @event.listens_for(db_engine.sync_engine, "begin")
    def begin_sqlite_transaction(connection: Connection) -> None:
        connection.exec_driver_sql("BEGIN")

    return db_engine


async def upgrade_database(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(_upgrade_database)


def _upgrade_database(connection: Connection) -> None:
    config = Config()
    config.set_main_option("script_location", "personal_agent:migrations")
    config.attributes["connection"] = connection
    command.upgrade(config, "head")
