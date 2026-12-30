"""Unified FastAPI Backend for NutriScore AI.

Run locally from the repository root:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from datetime import date
from typing import List, Optional

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.agent.tools import NutritionToolRegistry
from backend.agent.vision import extract_nutrition_from_image_bytes
from backend.agent.workflow import NutritionAgentWorkflow
from backend.database import AppDatabase
from backend.predictor import NutriScorePredictor
from backend.rag.pipeline import NutritionRAGPipeline
from backend.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AskRequest,
    AskResponse,
    DiaryCreateRequest,
    NutritionPredictRequest,
    NutritionPredictResponse,
    ResolveActionRequest,
    ShoppingItemCreateRequest,
)

load_dotenv(find_dotenv())

predictor: Optional[NutriScorePredictor] = None
rag_pipeline: Optional[NutritionRAGPipeline] = None
app_db: Optional[AppDatabase] = None
agent_workflow: Optional[NutritionAgentWorkflow] = None

@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor, rag_pipeline, app_db, agent_workflow
    app_db = AppDatabase()
    predictor = NutriScorePredictor()
    rag_pipeline = NutritionRAGPipeline()
    rag_pipeline.ensure_indexed()
    registry = NutritionToolRegistry(predictor=predictor, rag=rag_pipeline, db=app_db)
    agent_workflow = NutritionAgentWorkflow(registry=registry)
    yield

app = FastAPI(
    title="Supermarket Food Nutrition AI Advisor — Full-Stack API",
    description=(
        "Full-stack AI backend unifying LightGBM Nutri-Score prediction (/predict), "
        "RAG nutrition guidelines (/ask), Gemini Vision label extraction (/vision/extract), "
        "LangGraph AI Agent (/agent/chat), and MongoDB persistence (/diary, /shopping-list, /history)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["System"])
def home():
    return {
        "message": "Supermarket Food Nutrition AI Advisor API is running",
        "model_loaded": predictor is not None,
        "rag_chunks_indexed": rag_pipeline.store.count() if rag_pipeline else 0,
        "vector_backend": rag_pipeline.store.backend if rag_pipeline else None,
        "database_backend": app_db.backend if app_db else None,
        "llm_model": agent_workflow.model if agent_workflow else None,
        "docs": "/docs",
    }

@app.get("/health", tags=["System"])
def health():
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "rag_ready": rag_pipeline is not None and rag_pipeline.store.count() > 0,
        "agent_ready": agent_workflow is not None,
        "database_backend": app_db.backend if app_db else "unavailable",
    }

@app.post("/predict", response_model=NutritionPredictResponse, tags=["Prediction"])
def predict_nutriscore(payload: NutritionPredictRequest) -> NutritionPredictResponse:
    if predictor is None or app_db is None:
        raise HTTPException(status_code=503, detail="Prediction service not ready")
    res = predictor.predict(payload)
    app_db.log_prediction(payload.model_dump(exclude_none=True), res.model_dump())
    return res

@app.post("/ingest", tags=["RAG"])
def reingest_knowledge_base():
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG service not ready")
    return rag_pipeline.ingest()

@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_nutrition_guideline(payload: AskRequest) -> AskResponse:
    if rag_pipeline is None or app_db is None:
        raise HTTPException(status_code=503, detail="RAG service not ready")
    res = rag_pipeline.ask(payload.question, top_k=payload.top_k)
    app_db.log_qa(payload.question, res["answer"], res["citations"])
    return AskResponse(**res)

@app.post("/vision/extract", tags=["Vision & Agent"])
async def vision_extract(files: List[UploadFile] = File(...)):
    """Extract structured per-100g nutrition data from one or more uploaded food package photos."""
    results = []
    for idx, f in enumerate(files, start=1):
        img_bytes = await f.read()
        ext = extract_nutrition_from_image_bytes(img_bytes, mime_type=f.content_type or "image/png")
        results.append({"image_index": idx, "filename": f.filename, **ext})
    return {"count": len(results), "extractions": results}

@app.post("/agent/chat", response_model=AgentChatResponse, tags=["Vision & Agent"])
def agent_chat(payload: AgentChatRequest) -> AgentChatResponse:
    if agent_workflow is None:
        raise HTTPException(status_code=503, detail="Agent not ready")
    decoded = (
        [(base64.b64decode(im.data_base64), im.mime_type) for im in payload.images]
        if payload.images
        else None
    )
    try:
        res = agent_workflow.run(
            message=payload.message,
            session_id=payload.session_id,
            target_date=payload.target_date,
            images=decoded,
        )
        return AgentChatResponse(**res)
    except RuntimeError as exc:
        raise HTTPException(status_code=504, detail=f"LLM service temporarily busy or timed out. Please retry. ({exc})")

@app.post("/agent/chat-with-image", response_model=AgentChatResponse, tags=["Vision & Agent"])
async def agent_chat_with_image(
    message: str = Form(
        "Please read the nutrition label from the uploaded image, predict its Nutri-Score grade, and provide dietary advice."
    ),
    session_id: str = Form("user_001"),
    target_date: Optional[str] = Form(None),
    files: List[UploadFile] = File(...),
) -> AgentChatResponse:
    if agent_workflow is None:
        raise HTTPException(status_code=503, detail="Agent not ready")
    images = [(await f.read(), f.content_type or "image/png") for f in files]
    names = [f.filename or f"image_{i+1}.png" for i, f in enumerate(files)]
    try:
        res = agent_workflow.run(
            message=message,
            session_id=session_id,
            target_date=target_date,
            images=images,
            image_names=names,
        )
        return AgentChatResponse(**res)
    except RuntimeError as exc:
        raise HTTPException(status_code=504, detail=f"LLM service temporarily busy or timed out. Please retry. ({exc})")

@app.get("/agent/chat-history", tags=["Vision & Agent"])
def get_agent_chat_history(session_id: str = "user_001", target_date: Optional[str] = None):
    """Retrieve persisted chat messages for a given date plus all dates that have saved chat records."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    active_date = target_date or date.today().isoformat()
    messages = app_db.list_chat_history(session_id=session_id, target_date=active_date)
    dates = app_db.list_chat_dates(session_id=session_id)
    return {
        "session_id": session_id,
        "selected_date": active_date,
        "available_dates": dates,
        "messages": messages,
    }

@app.delete("/agent/session/{session_id}", tags=["Vision & Agent"])
def clear_agent_session(session_id: str, target_date: Optional[str] = None):
    """Clear persisted chat conversation history for a session on the specified date (defaults to today)."""
    if agent_workflow is None:
        raise HTTPException(status_code=503, detail="Agent not ready")
    active_date = target_date or date.today().isoformat()
    removed = agent_workflow.clear_session(session_id, target_date=active_date)
    return {"session_id": session_id, "date": active_date, "cleared_messages": removed}

@app.get("/agent/pending-actions", tags=["Vision & Agent"])
def get_pending_actions(session_id: str = "user_001", target_date: Optional[str] = None):
    """List pending one-time sensitive actions (update/delete) awaiting explicit user approval."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    active_date = target_date or date.today().isoformat()
    return {
        "session_id": session_id,
        "date": active_date,
        "pending_actions": app_db.list_pending_actions(
            session_id=session_id, target_date=active_date, only_pending=True
        ),
    }

@app.post("/agent/pending-actions/{action_id}/resolve", tags=["Vision & Agent"])
def resolve_pending_action(action_id: str, payload: ResolveActionRequest):
    """Approve (one-time) or reject a pending sensitive update/delete action."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    act = app_db.get_pending_action(action_id)
    if not act:
        raise HTTPException(status_code=404, detail="Pending action not found")

    res = app_db.resolve_pending_action(action_id=action_id, approve=payload.approve)
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])

    if payload.approve:
        note = f"✅ **One-time permission approved & executed:** {act['summary']} *(This permission has been consumed; future updates or deletions will require new confirmation.)*"
    else:
        note = f"❌ **Action cancelled by user:** {act['summary']} *(No records were modified.)*"

    app_db.append_chat_message(
        session_id=act["session_id"],
        target_date=act["date"],
        role="assistant",
        content=note,
    )
    app_db.log_agent_interaction(
        session_id=act["session_id"],
        message=f"[One-time UI Confirmation: {'APPROVE' if payload.approve else 'REJECT'} {action_id}]",
        reply=note,
        tool_trace=[
            {
                "step": 1,
                "tool": "confirm_pending_action",
                "args": {"action_id": action_id, "approve": payload.approve},
                "result_summary": f"{res.get('status')}: {act['summary']}",
            }
        ],
        citations=[],
        had_images=False,
        entry_date=act["date"],
    )
    return res

@app.get("/diary", tags=["Database & Actions"])
def get_food_diary(session_id: str = "user_001", target_date: Optional[str] = None):
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    entries = app_db.list_diary(session_id=session_id)
    summary = app_db.get_daily_summary(session_id=session_id, target_date=target_date)
    dates = sorted({e.get("date") for e in entries if e.get("date")} | {summary["date"]}, reverse=True)
    return {
        "session_id": session_id,
        "storage_backend": app_db.backend,
        "selected_date": summary["date"],
        "available_dates": dates,
        "summary": summary,
        "entries": entries,
    }

@app.post("/diary", tags=["Database & Actions"])
def create_food_diary_entry(payload: DiaryCreateRequest):
    """Directly add a predicted food item to the Food Diary database."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    return app_db.log_diary_entry(
        session_id=payload.session_id,
        product_name=payload.product_name,
        serving_size_g=payload.serving_size_g,
        predicted_grade=payload.predicted_grade,
        energy_kcal_100g=payload.energy_kcal_100g,
        sugars_100g=payload.sugars_100g,
        saturated_fat_100g=payload.saturated_fat_100g,
        salt_100g=payload.salt_100g,
        proteins_100g=payload.proteins_100g,
        meal_label=payload.meal_label,
        entry_date=payload.entry_date,
    )

@app.delete("/diary/{record_id}", tags=["Database & Actions"])
def delete_diary_record(record_id: str):
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    deleted = app_db.delete_diary_entry(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Diary record not found")
    return {"deleted": True, "record_id": record_id}

@app.get("/shopping-list", tags=["Database & Actions"])
def get_shopping_list(session_id: str = "user_001"):
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    items = app_db.list_shopping_items(session_id=session_id)
    dates = sorted({it.get("date") for it in items if it.get("date")}, reverse=True)
    return {
        "session_id": session_id,
        "storage_backend": app_db.backend,
        "available_dates": dates,
        "items": items,
    }

@app.post("/shopping-list", tags=["Database & Actions"])
def create_shopping_list_item(payload: ShoppingItemCreateRequest):
    """Directly add a predicted product to the Healthy Shopping List database."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    return app_db.save_shopping_item(
        session_id=payload.session_id,
        product_name=payload.product_name,
        recommended_grade=payload.recommended_grade,
        reason=payload.reason,
        replaces_product=payload.replaces_product,
        entry_date=payload.entry_date,
    )

@app.delete("/shopping-list/{item_id}", tags=["Database & Actions"])
def delete_shopping_item(item_id: str):
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    deleted = app_db.delete_shopping_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Shopping item not found")
    return {"deleted": True, "item_id": item_id}

@app.get("/history", tags=["Database & Actions"])
def get_system_history(limit: int = 200):
    """Inspect stored user requests, predictions, RAG Q&A logs, and agent responses."""
    if app_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    return app_db.get_history(limit=limit)
