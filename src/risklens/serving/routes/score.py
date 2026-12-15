from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from risklens.serving.middleware import DECISION_COUNTER
from risklens.serving.schemas import ScoreRequest, ScoreResponse

router = APIRouter(prefix="/v1", tags=["scoring"])


@router.post("/score", response_model=ScoreResponse)
async def score_transaction(payload: ScoreRequest, request: Request) -> ScoreResponse:
    service = request.app.state.scoring_service
    result: ScoreResponse = service.score_transaction(payload, persist_sync=False)
    DECISION_COUNTER.labels(action=result.action).inc()
    return result


@router.get("/stream")
async def stream_live_transactions(request: Request) -> StreamingResponse:
    """Server-Sent Events (SSE) stream feeding the React Live Feed page."""
    service = request.app.state.scoring_service
    queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=100)
    service.sse_subscribers.add(queue)

    async def event_generator():
        try:
            # Flush recent backlog immediately on connect
            for item in list(service.recent_events)[:25][::-1]:
                yield f"data: {json.dumps(item)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            service.sse_subscribers.discard(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")