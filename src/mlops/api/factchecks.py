import asyncio
import math
import ssl
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict
from sqlalchemy import insert, select, update

from mlops.agent.contracts import PROMPT_VERSION, TERMINAL, FactcheckRequest
from mlops.agent.storage import validate_image
from mlops.core import telemetry
from mlops.db import task_results
from mlops.db.factcheck import factchecks, images
from mlops.messaging import TaskMessage
from mlops.producer.publisher import PublishUncertain, QueueOverloaded, UnroutableTask

router = APIRouter(prefix="/api/v1")
PUBLIC_FIELDS = [c for c in factchecks.c if c.name != "checkpoint"]


def repo(request):
    return request.app.state.agent_repository


@router.post("/factchecks", status_code=202)
async def submit(payload: FactcheckRequest, request: Request):
    settings = request.app.state.settings
    if len(payload.image_ids) > settings.image_max_count:
        raise HTTPException(422, "Too many images")
    image_ids = [str(i) for i in payload.image_ids]
    task_id = str(uuid4())
    repository = repo(request)
    checkpoint = {"search_mode": settings.search_mode} if payload.mode == "deep" else {}
    if payload.approve_llm_for_task and settings.llm_enabled and not settings.llm_mock_mode:
        checkpoint["llm_consent"] = True
    if payload.approve_web_for_task and settings.search_mode == "live":
        checkpoint["web_consent"] = True
    async with repository.engine.begin() as c:
        if image_ids:
            found = (
                (await c.execute(select(images.c.image_id).where(images.c.image_id.in_(image_ids))))
                .scalars()
                .all()
            )
            if set(found) != set(image_ids):
                raise HTTPException(422, "Unknown image ID")
        await c.execute(
            insert(factchecks).values(
                task_id=task_id,
                text=payload.text,
                mode=payload.mode,
                status="queued",
                image_ids=image_ids,
                sources=[],
                model_name=settings.llm_model
                if payload.mode == "deep"
                else settings.mlflow_model_name,
                prompt_version=PROMPT_VERSION if payload.mode == "deep" else None,
                is_mock=int(settings.llm_mock_mode and payload.mode == "deep"),
                checkpoint=checkpoint,
            )
        )
        if payload.mode == "deep":
            await repository.enqueue(c, task_id)
    telemetry.factcheck_requests.add(1, {"mode": payload.mode})
    request.state.task_id = task_id
    publisher = (
        request.app.state.agent_publisher if payload.mode == "deep" else request.app.state.publisher
    )
    try:
        if payload.mode == "deep":
            await repository.dispatch_task(task_id, publisher, shed_load=True)
        else:
            await publisher.publish_once(TaskMessage(task_id, payload.text))
    except QueueOverloaded, UnroutableTask:
        async with repository.engine.begin() as c:
            await c.execute(
                update(factchecks)
                .where(factchecks.c.task_id == task_id, factchecks.c.status.not_in(TERMINAL))
                .values(status="rejected", error="queue_rejected")
            )
        raise HTTPException(
            503,
            {"message": "Task not accepted", "task_id": task_id},
            headers={"Retry-After": str(max(1, math.ceil(settings.inference_delay_seconds)))},
        ) from None
    except PublishUncertain:
        # Deep outbox remains durable; redispatch is safe and never repeats a paid call.
        raise HTTPException(
            503,
            {"message": "Publication outcome unknown", "task_id": task_id},
            headers={"Retry-After": "1"},
        ) from None
    return {"task_id": task_id}


@router.get("/factchecks")
async def history(
    request: Request, limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)
):
    async with repo(request).engine.connect() as c:
        rows = (
            (
                await c.execute(
                    select(*PUBLIC_FIELDS)
                    .order_by(factchecks.c.created_at.desc(), factchecks.c.task_id)
                    .limit(limit)
                    .offset(offset)
                )
            )
            .mappings()
            .all()
        )
    return {"items": [dict(r) for r in rows]}


@router.get("/factchecks/{task_id}")
async def detail(task_id: UUID, request: Request):
    task_id = str(task_id)
    row = await repo(request).get_task(task_id)
    if not row:
        raise HTTPException(404, "Task not found")
    result = {k: v for k, v in row.items() if k != "checkpoint"}
    # Legacy Fast worker results remain the canonical prediction record.
    if row["mode"] == "fast" and row["status"] not in {"completed", "failed", "rejected"}:
        async with repo(request).engine.connect() as c:
            legacy = (
                (await c.execute(select(task_results).where(task_results.c.task_id == task_id)))
                .mappings()
                .first()
            )
        if legacy:
            result.update(
                status="completed",
                verdict=legacy["prediction"],
                model_name=legacy["model_name"],
                model_version=legacy["model_version"],
                processing_seconds=legacy["processing_seconds"],
            )
    calls = await repo(request).pending(task_id)
    result["approvals"] = [
        dict(p)
        for p in calls
        if row["status"] not in TERMINAL or p["status"] in {"in_flight", "unknown"}
    ]
    checkpoint = row["checkpoint"]
    result["trace"] = checkpoint.get("trace", [])
    if row["mode"] == "deep":
        legacy_limits = next(
            (
                checkpoint[key]
                for key in ("llm_consent", "web_consent")
                if isinstance(checkpoint.get(key), dict)
            ),
            None,
        )
        result["progress"] = {
            "stage": checkpoint.get("stage"),
            "limit_reason": checkpoint.get("limit_reason"),
            "limits": legacy_limits,
            "task_approval": "llm_consent" in checkpoint,
            "search_mode": checkpoint.get("search_mode"),
        }
        if not row["is_mock"] and (row["status"] not in TERMINAL or row["status"] == "cancelled"):
            result["llm_calls"] = await repo(request).live_call_count(task_id)
    return jsonable_encoder(result)


@router.post("/factchecks/{task_id}/cancel")
async def cancel(task_id: UUID, request: Request):
    try:
        status = await repo(request).cancel_task(str(task_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    if status is None:
        raise HTTPException(404, "Task not found")
    return {"task_id": str(task_id), "status": status}


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approve: bool


@router.post("/calls/{call_id}/decision", status_code=202)
async def decide(call_id: UUID, payload: Decision, request: Request):
    try:
        task_id = await repo(request).decide(str(call_id), payload.approve)
    except ValueError:
        raise HTTPException(409, "Permission already consumed or decided") from None
    if not task_id:
        raise HTTPException(404, "Call not found")
    # Outbox dispatch is independent of the HTTP response and survives restarts.
    return {"task_id": task_id, "approved": payload.approve}


@router.post("/images", status_code=201)
async def upload_image(request: Request):
    settings = request.app.state.settings
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(415, "Allowed formats: PNG, JPEG, WebP")
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > settings.image_max_bytes:
            raise HTTPException(413, "Image exceeds size limit")
        chunks.extend(chunk)
    try:
        image = await asyncio.to_thread(validate_image, bytes(chunks), content_type, settings)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    try:
        metadata = await request.app.state.image_store.put(image)
    except Exception:
        raise HTTPException(503, "Image storage unavailable") from None
    try:
        async with repo(request).engine.begin() as c:
            await c.execute(insert(images).values(**metadata))
    except Exception:
        await request.app.state.image_store.delete(metadata)
        raise
    return {k: v for k, v in metadata.items() if k != "object_key"}


@router.get("/images/{image_id}")
async def get_image(image_id: UUID, request: Request):
    async with repo(request).engine.connect() as c:
        metadata = (
            (await c.execute(select(images).where(images.c.image_id == str(image_id))))
            .mappings()
            .first()
        )
    if not metadata:
        raise HTTPException(404, "Image not found")
    try:
        data = await request.app.state.image_store.get(metadata)
    except Exception:
        raise HTTPException(503, "Image storage unavailable") from None
    return Response(
        data,
        media_type=metadata["content_type"],
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"},
    )


@router.get("/agent/config")
async def agent_config(request: Request):
    settings = request.app.state.settings
    return {
        "mock": settings.llm_mock_mode,
        "live_enabled": settings.llm_enabled,
        "require_approval": True,
        "model": settings.llm_model,
        "search_mode": settings.search_mode,
        "bonsai_limits": settings.bonsai_limits,
        "image_max_bytes": settings.image_max_bytes,
        "image_max_count": settings.image_max_count,
    }


@router.post("/agent/connection-check")
async def connection_check(request: Request):
    settings = request.app.state.settings
    url = urlsplit(settings.llm_base_url)
    host = url.hostname
    if host is None:
        return {"ok": False, "stage": "config", "error": "invalid_host"}
    started = monotonic()
    writer = None
    stage = "tcp"
    try:
        async with asyncio.timeout(8):
            _, writer = await asyncio.open_connection(host, url.port or 443)
            stage = "tls"
            await writer.start_tls(ssl.create_default_context(), server_hostname=host)
        return {"ok": True, "stage": stage, "elapsed_ms": round(1000 * (monotonic() - started))}
    except TimeoutError:
        return {"ok": False, "stage": stage, "error": "timeout"}
    except ssl.SSLError:
        return {"ok": False, "stage": stage, "error": "tls_error"}
    except OSError:
        return {"ok": False, "stage": stage, "error": "network_error"}
    finally:
        if writer is not None:
            writer.close()
