import logging
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from sqlalchemy.ext.asyncio import async_sessionmaker

from mlops.agent.repository import Repository
from mlops.agent.storage import S3ImageStore
from mlops.api.factchecks import router as factcheck_router
from mlops.api.healthz import router as healthz_router
from mlops.api.process import router as process_router
from mlops.api.v1.router import router as v1_router
from mlops.config import Settings
from mlops.core import telemetry
from mlops.core.logging import configure_logging, task_id
from mlops.db.session import create_db_engine, initialize_database
from mlops.producer.publisher import QueueConfig, RabbitPublisher

configure_logging()
telemetry.configure_telemetry("mlops-api")

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_db_engine()

    app.state.session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
    )

    logger.info("startup")

    try:
        settings = Settings()
        app.state.settings = settings
        app.state.agent_repository = Repository(engine)
        app.state.image_store = S3ImageStore(settings)
        await initialize_database(engine)
        async with AsyncExitStack() as stack:
            publisher = await stack.enter_async_context(
                RabbitPublisher(
                    settings.rabbitmq_url,
                    QueueConfig(settings.queue_name, settings.queue_max_length or None),
                    confirm_timeout=1,
                )
            )
            app.state.publisher = publisher
            app.state.agent_publisher = await stack.enter_async_context(
                RabbitPublisher(
                    settings.rabbitmq_url,
                    QueueConfig(settings.agent_queue_name, settings.agent_queue_max_length),
                    confirm_timeout=1,
                )
            )
            yield
    finally:
        logger.info("shutdown_started")
        app.state.publisher = None
        await engine.dispose()
        logger.info("shutdown_completed")


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def same_origin_mutations(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
        from urllib.parse import urlsplit

        parsed = urlsplit(origin)
        if parsed.scheme != request.url.scheme or parsed.netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin mutations are blocked"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path == "/" or request.url.path.startswith(("/static/", "/api/")):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
    return response


@app.middleware("http")
async def log_requests(
    request: Request,
    call_next,
):
    start = perf_counter()

    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        duration = perf_counter() - start
        route = getattr(request.scope.get("route"), "path", "unmatched")
        method = request.method if request.method in {"GET", "POST"} else "OTHER"
        labels = {"route": route, "method": method, "status_code": status}
        telemetry.api_requests.add(1, labels)
        telemetry.api_duration.record(duration, {"route": route, "method": method})
        if route not in {"/healthz", "/api/v1/health"}:
            token = task_id.set(getattr(request.state, "task_id", None))
            try:
                logger.info(
                    "request_completed", extra={**labels, "duration_ms": round(duration * 1000, 2)}
                )
            finally:
                task_id.reset(token)


app.include_router(healthz_router)
app.include_router(process_router)
app.include_router(v1_router)
app.include_router(factcheck_router)
static_directory = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_directory), name="static")


@app.get("/", include_in_schema=False)
async def chat():
    return FileResponse(static_directory / "index.html")


FastAPIInstrumentor.instrument_app(
    app, excluded_urls="healthz,api/v1/health", exclude_spans=["receive", "send"]
)
