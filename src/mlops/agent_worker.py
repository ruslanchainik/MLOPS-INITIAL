"""Independent Agent Queue consumer; safe redispatch never repeats a sent LLM call."""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, suppress

import pandas as pd
from aio_pika.exceptions import AMQPError
from faststream import AckPolicy
from faststream.asgi import AsgiFastStream, make_ping_asgi
from faststream.rabbit import Channel, RabbitBroker, RabbitMessage, RabbitQueue
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from faststream.rabbit.schemas import QueueType
from pamqp.commands import Basic
from sqlalchemy import select

from mlops.agent.client import ControlledLLM
from mlops.agent.contracts import TERMINAL, TaskBusy
from mlops.agent.harness import AgentHarness
from mlops.agent.repository import Repository
from mlops.agent.storage import S3ImageStore
from mlops.agent.tools import ToolRunner
from mlops.config import Settings
from mlops.core import telemetry
from mlops.core.logging import configure_logging, task_id
from mlops.db.factcheck import images
from mlops.db.session import create_db_engine, initialize_database
from mlops.messaging import AgentTaskMessage
from mlops.model import load_registered_model, single_binary_prediction
from mlops.producer.publisher import PublishUncertain, QueueConfig, RabbitPublisher, retry_delay

settings = Settings()
configure_logging()
telemetry.configure_telemetry("mlops-agent-worker")
logger = logging.getLogger(__name__)
queue = QueueConfig(settings.agent_queue_name, settings.agent_queue_max_length)
broker = RabbitBroker(
    settings.rabbitmq_url,
    logger=logging.getLogger("mlops.agent.broker"),
    middlewares=[RabbitTelemetryMiddleware()],
    graceful_timeout=60,
    default_channel=Channel(prefetch_count=1, publisher_confirms=True, on_return_raises=True),
)
repository = llm = tools = engine = loaded = None


async def classify(text):
    global loaded
    if loaded is None:
        loaded = await asyncio.to_thread(load_registered_model, settings)
    prediction = single_binary_prediction(
        await asyncio.to_thread(loaded.model.predict, pd.DataFrame({"text": [text]}))
    )
    return {
        "prediction": prediction,
        "model_name": loaded.name,
        "model_version": loaded.version,
        "statistical_baseline_only": True,
    }


async def dispatch_outbox(repository, publisher):
    while True:
        try:
            for row in await repository.dispatches():
                await repository.dispatch_task(row["task_id"], publisher)
        except Exception:
            # Broker/database transport recovery only. No external API is called here.
            logger.warning("agent_dispatch_deferred")
        await asyncio.sleep(1)


@asynccontextmanager
async def lifespan():
    global repository, llm, tools, engine
    engine = create_db_engine()
    repository = Repository(engine)
    store = S3ImageStore(settings)
    llm = ControlledLLM(settings, repository, image_store=store)
    tools = ToolRunner(settings, repository, classify)
    dispatcher = None
    try:
        await initialize_database(engine)
        await broker.connect()
        await broker.declare_queue(RabbitQueue(queue.name + ".dlq", durable=True))
        await broker.declare_queue(
            RabbitQueue(
                queue.name + ".retry",
                QueueType.QUORUM,
                arguments={
                    "x-message-ttl": 100,
                    "x-overflow": "reject-publish",
                    "x-dead-letter-exchange": "",
                    "x-dead-letter-routing-key": queue.name,
                    "x-dead-letter-strategy": "at-least-once",
                },
            )
        )
        async with RabbitPublisher(settings.rabbitmq_url, queue, confirm_timeout=1) as publisher:
            dispatcher = asyncio.create_task(dispatch_outbox(repository, publisher))
            yield
    finally:
        if dispatcher:
            dispatcher.cancel()
            with suppress(asyncio.CancelledError):
                await dispatcher
        await llm.transport.close()
        await engine.dispose()


app = AsgiFastStream(
    broker, lifespan=lifespan, asgi_routes=[("/health", make_ping_asgi(broker, timeout=1))]
)


@broker.subscriber(
    RabbitQueue(queue.name, durable=True, arguments=queue.arguments),
    ack_policy=AckPolicy.MANUAL,
    decoder=lambda message: message.body,
)
async def handle_task(body: bytes, message: RabbitMessage):
    token = task_id.set(message.message_id)
    attempt = message.headers.get("attempt", 0)
    attempt = attempt if type(attempt) is int and attempt >= 0 else 2
    try:
        task = AgentTaskMessage(**json.loads(body))
        row = await repository.get_task(task.task_id)
        if not row or row["mode"] != "deep":
            raise ValueError("Unknown agent task")
        if row["status"] in TERMINAL:
            await message.ack()
            return
        async with repository.engine.connect() as c:
            rows = (
                (await c.execute(select(images).where(images.c.image_id.in_(row["image_ids"]))))
                .mappings()
                .all()
                if row["image_ids"]
                else []
            )
        metadata = {r["image_id"]: r for r in rows}
        if set(metadata) != set(row["image_ids"]):
            raise ValueError("Missing image object")
        await AgentHarness(settings, repository, llm, tools).run(
            task.task_id, [metadata[i] for i in row["image_ids"]]
        )
    except TaskBusy:
        # Lock contention is not a failed processing attempt. A confirmed retry
        # retains a copy even if the owner's original AMQP channel disappeared.
        await transfer_failed_task(body, message, queue.name + ".retry", attempt)
    except Exception:
        logger.warning("agent_delivery_failed", extra={"attempt": attempt + 1})
        await transfer_failed_task(
            body, message, queue.name + (".retry" if attempt < 2 else ".dlq"), attempt + 1
        )
        if attempt >= 2 and "task" in locals():
            await repository.fail_task(task.task_id)
    finally:
        task_id.reset(token)
    await message.ack()


async def transfer_failed_task(body, message, target, attempt):
    # Same confirmed, persistent handoff semantics as the existing ML Worker.
    failures = 0
    headers = {**message.headers, "attempt": attempt, "published_at_epoch": repr(time.time())}
    while True:
        try:
            async with asyncio.timeout(3):
                confirm = await broker.publish(
                    body,
                    queue=target,
                    persist=True,
                    timeout=3,
                    content_type="application/json",
                    message_id=message.message_id,
                    headers=headers,
                )
            if not isinstance(confirm, Basic.Ack):
                raise PublishUncertain("Agent handoff unconfirmed")
            return
        except AMQPError, PublishUncertain, TimeoutError, ConnectionError, OSError:
            failures += 1
            await asyncio.sleep(retry_delay(failures))
