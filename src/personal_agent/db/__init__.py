from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from sqlite3 import LEGACY_TRANSACTION_CONTROL

from alembic import command
from alembic.config import Config
from sqlalchemy import Column, ForeignKey, Index, MetaData, Table, Text, event
from sqlalchemy.engine import URL, Connection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

metadata = MetaData()

conversations = Table(
    "conversations",
    metadata,
    Column("id", Text, primary_key=True),
    Column("started_at", Text, nullable=False),
    Column("ended_at", Text),
)
Index(
    "conversations_active_idx",
    conversations.c.ended_at.is_(None),
    unique=True,
    sqlite_where=conversations.c.ended_at.is_(None),
)

messages = Table(
    "messages",
    metadata,
    Column("id", Text, primary_key=True),
    Column(
        "conversation_id",
        Text,
        ForeignKey("conversations.id", name="messages_conversation_id_fk"),
        nullable=False,
    ),
    Column("payload", Text, nullable=False),
    Column("created_at", Text, nullable=False),
)
Index("messages_conversation_id_id_idx", messages.c.conversation_id, messages.c.id)
Index("messages_created_at_idx", messages.c.created_at.asc())

agents = Table(
    "agents",
    metadata,
    Column("id", Text, primary_key=True),
    Column("data", Text, nullable=False),
)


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
