from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from risklens.serving.schemas import CaseLabelRequest

router = APIRouter(prefix="/v1", tags=["cases"])


@router.get("/cases")
async def list_cases(
    request: Request,
    action: str = Query(default="review"),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    service = request.app.state.scoring_service
    return service.repo.list_cases(action_filter=action, limit=limit)


@router.get("/cases/{transaction_id}")
async def get_case_detail(transaction_id: str, request: Request) -> dict[str, Any]:
    service = request.app.state.scoring_service
    detail = service.build_case_detail(transaction_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Case '{transaction_id}' not found.")
    return detail


@router.post("/cases/{transaction_id}/label")
async def label_case(
    transaction_id: str, payload: CaseLabelRequest, request: Request
) -> dict[str, Any]:
    service = request.app.state.scoring_service
    updated = service.repo.label_case(
        transaction_id=transaction_id,
        label=payload.label,
        analyst_id=payload.analyst_id,
        notes=payload.notes,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Case '{transaction_id}' not found.")
    return updated