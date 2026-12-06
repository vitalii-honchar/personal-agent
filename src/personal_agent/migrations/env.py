import asyncio

from alembic import context
from sqlalchemy.engine import URL, Connection

from personal_agent.db import create_db_engine, metadata
from personal_agent.db.settings import DatabaseSettings


def run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=metadata,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations(path: str) -> None:
    engine = create_db_engine(path)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    database_path = DatabaseSettings().database_path
    context.configure(
        url=URL.create("sqlite+aiosqlite", database=database_path),
        target_metadata=metadata,
        literal_binds=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    connection = context.config.attributes.get("connection")
    if connection is None:
        asyncio.run(run_async_migrations(DatabaseSettings().database_path))
    else:
        run_migrations(connection)
