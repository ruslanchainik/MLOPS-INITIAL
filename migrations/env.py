import asyncio

from alembic import context

from mlops.db import factcheck as _factcheck  # noqa: F401
from mlops.db import metadata
from mlops.db.session import create_db_engine


def run_migrations(connection):
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


async def migrate():
    engine = create_db_engine()
    try:
        async with engine.connect() as connection:
            await connection.run_sync(run_migrations)
    finally:
        await engine.dispose()


asyncio.run(migrate())
