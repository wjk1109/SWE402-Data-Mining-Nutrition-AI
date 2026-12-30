"""LangGraph ReAct Agentic Workflow inside the unified backend (Multimodal + Tool Calling)."""
from __future__ import annotations

import json
import os
import time
from datetime import date
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import requests
from dotenv import find_dotenv, load_dotenv
from langgraph.graph import END, StateGraph

from backend.agent.tools import TOOL_DECLARATIONS, NutritionToolRegistry
from backend.agent.vision import extract_nutrition_from_image_bytes

load_dotenv(find_dotenv())

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

AGENT_SYSTEM_PROMPT = """You are the **Supermarket Food Nutrition AI Advisor**, an autonomous assistant combining:
1. A trained LightGBM Nutri-Score (A–E) prediction model (`predict_nutriscore`),
2. An authoritative RAG nutrition guideline knowledge base (`search_nutrition_guidelines`),
3. Action tools to log consumed meals (`log_food_diary`) and save healthy recommendations (`save_shopping_item`).

Follow these rules strictly:
1. **Do NOT guess missing core nutrition numbers**: If the user asks whether a product is healthy without providing at least 2 core per-100g nutrition numbers AND without uploading a readable nutrition label image, DO NOT call `predict_nutriscore`. Politely ask for key per-100g values (energy, sugars, saturated fat, salt/sodium) or invite them to upload a label photo.
2. **Use tools selectively**:
   - For pure guideline/policy questions, call ONLY `search_nutrition_guidelines`.
   - For food evaluation, call `predict_nutriscore` (for each item if comparing or logging a multi-item meal) AND `search_nutrition_guidelines`.
   - When the user asks to record what they ate/bought today, call `log_food_diary` with the actual `serving_size_g` and normalized per-100g values returned by `predict_nutriscore`.
   - When the user asks to save a healthy winner or swap to their shopping list, call `save_shopping_item`.
3. **Multimodal image transparency**: Echo back key numbers extracted from uploaded images (and note if converted from per-serving to per-100g) so users can verify decimals. If an image is blurry or not a nutrition label, ask for a clearer photo or manual values.
4. **Imputed-field transparency**: Whenever `predict_nutriscore` returns non-empty `imputed_fields`, briefly mention which secondary fields were estimated via category medians.
5. **Multi-source threshold clarity & citations**: Distinguish daily total intake limits (WHO: 25g ideal / 50g standard free sugars, 5g salt) from per-100g thresholds (UK FSA / MOH HCL / Nutri-Score). Cite inline as `[Source: <source_file> | <section>]`.
6. **Sensitive Update / Delete Approval Policy (STRICT ONE-TIME HUMAN-IN-THE-LOOP)**:
   - Whenever the user asks to **update or delete** any record in `food_diary` or `shopping_list`:
     a) First call `get_diary_and_shopping_list` to verify the exact `record_id` / `item_id` and current details.
     b) Next call the corresponding `request_update_*` or `request_delete_*` tool to create a pending confirmation.
     c) **STOP immediately** after creating the pending action — NEVER call `confirm_pending_action` in the same turn. Clearly show the user what will be updated or deleted and ask them for explicit one-time confirmation (reply "Yes / Confirm" or click "Approve Once").
     d) Only in a **later user turn**, when the user explicitly confirms or rejects a pending action listed in `[Pending Actions Awaiting Confirmation]`, call `confirm_pending_action(action_id, approve=True/False)`.
     e) Permission is strictly **one-time**: every subsequent delete or update requires creating a new pending confirmation and asking the user again.
7. **Language & safety**: Reply in the same language as the user (Chinese or English). Include a concise non-medical-advice note when appropriate."""

class AgentState(TypedDict):
    session_id: str
    target_date: str
    contents: List[Dict[str, Any]]
    pending_calls: List[Dict[str, Any]]
    created_action_ids: List[str]
    tool_trace: List[Dict[str, Any]]
    citations: List[str]
    step_count: int
    max_steps: int
    final_reply: str

def _summarize_tool_result(tool_name: str, result: Dict[str, Any]) -> str:
    if "error" in result:
        return f"Error: {result['error'][:120]}"
    if tool_name == "predict_nutriscore":
        return f"Grade {result.get('predicted_grade')} (conf={result.get('confidence')}, imputed={len(result.get('imputed_fields', []))})"
    if tool_name == "search_nutrition_guidelines":
        passages = result.get("passages", [])
        srcs = sorted({p["source_file"] for p in passages})
        return f"{len(passages)} passages from {', '.join(srcs)}"
    if tool_name == "log_food_diary":
        e = result.get("entry", {})
        s = result.get("today_summary", {})
        pct25 = s.get("who_limit_progress_pct", {}).get("sugar_vs_25g_ideal_pct")
        return f"Logged {e.get('serving_size_g')}g {e.get('product_name')} (id={e.get('record_id')}); day sugar={s.get('totals', {}).get('sugars_g')}g ({pct25}% of 25g)"
    if tool_name == "save_shopping_item":
        item = result.get("item", {})
        return f"Saved '{item.get('product_name')}' (id={item.get('item_id')})"
    if tool_name == "get_diary_and_shopping_list":
        return f"{len(result.get('food_diary_entries', []))} diary entries, {len(result.get('shopping_list_items', []))} shopping items"
    if tool_name.startswith("request_"):
        return f"Pending approval ({result.get('action_id')}): {result.get('summary')}"
    if tool_name == "confirm_pending_action":
        return f"{result.get('status')}: {result.get('summary')}"
    return "OK"

class NutritionAgentWorkflow:
    def __init__(self, registry: NutritionToolRegistry, max_steps: int = 6) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured in environment / .env")

        self.registry = registry
        self.max_steps = max_steps
        self._sessions: Dict[str, List[Dict[str, Any]]] = {}
        self.graph = self._build_graph()

    def _call_gemini(self, contents: List[Dict[str, Any]], allow_tools: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": AGENT_SYSTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1200},
        }
        if allow_tools:
            payload["tools"] = [{"functionDeclarations": TOOL_DECLARATIONS}]

        candidates = [self.model, "gemini-flash-lite-latest", "gemini-flash-latest"]
        last_err = ""
        for attempt in range(4):
            mdl = candidates[min(attempt, len(candidates) - 1)] if attempt >= 1 else self.model
            url = f"{GEMINI_API_BASE}/models/{mdl}:generateContent?key={self.api_key}"
            try:
                resp = requests.post(url, json=payload, timeout=(10, 45))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_err = f"(network timeout/error on {mdl}): {exc}"
                if attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            if resp.status_code == 200:
                return resp.json()
            last_err = f"({resp.status_code} on {mdl}): {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            break
        raise RuntimeError(f"Gemini Agent call failed {last_err}")

    def _agent_node(self, state: AgentState) -> Dict[str, Any]:
        allow_tools = state["step_count"] < state["max_steps"]
        data = self._call_gemini(state["contents"], allow_tools=allow_tools)
        candidate = data["candidates"][0]["content"]
        parts = candidate.get("parts", [])

        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        text_parts = [p["text"] for p in parts if "text" in p]

        new_contents = list(state["contents"]) + [candidate]
        if calls and allow_tools:
            return {
                "contents": new_contents,
                "pending_calls": calls,
                "step_count": state["step_count"] + 1,
            }

        reply = "\n".join(text_parts).strip() or "I could not generate a response."
        return {"contents": new_contents, "pending_calls": [], "final_reply": reply}

    def _tool_node(self, state: AgentState) -> Dict[str, Any]:
        trace = list(state["tool_trace"])
        citations = list(state["citations"])
        created_set = set(state.get("created_action_ids", []))
        response_parts: List[Dict[str, Any]] = []

        for call in state["pending_calls"]:
            name = call["name"]
            args = call.get("args") or {}
            result = self.registry.execute(
                name,
                args,
                session_id=state["session_id"],
                target_date=state["target_date"],
                created_this_turn=created_set,
            )

            if name == "search_nutrition_guidelines":
                for p in result.get("passages", []):
                    src = p.get("source_file")
                    if src and src not in citations:
                        citations.append(src)

            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": name,
                    "args": args,
                    "result_summary": _summarize_tool_result(name, result),
                }
            )
            response_parts.append(
                {"functionResponse": {"name": name, "response": {"result": result}}}
            )

        new_contents = list(state["contents"]) + [{"role": "user", "parts": response_parts}]
        return {
            "contents": new_contents,
            "pending_calls": [],
            "created_action_ids": sorted(created_set),
            "tool_trace": trace,
            "citations": citations,
        }

    @staticmethod
    def _route_after_agent(state: AgentState) -> str:
        return "tools" if state.get("pending_calls") else END

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tool_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", self._route_after_agent, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
        return builder.compile()

    def _load_db_history_as_contents(self, session_id: str, target_date: str) -> List[Dict[str, Any]]:
        """Reconstruct Gemini multi-turn conversation history for (session_id, target_date) from DB."""
        saved = self.registry.db.list_chat_history(session_id=session_id, target_date=target_date)
        contents: List[Dict[str, Any]] = []
        for rec in saved[-12:]:
            role = "user" if rec.get("role") == "user" else "model"
            txt = rec.get("content", "")
            if role == "user" and rec.get("vision_extractions"):
                ext_block = json.dumps(rec["vision_extractions"], ensure_ascii=False)
                txt = f"{txt}\n\n[Uploaded Food Package Image Extraction Results (via Gemini Vision)]:\n{ext_block}"
            contents.append({"role": role, "parts": [{"text": txt}]})
        return contents

    def run(
        self,
        message: str,
        session_id: str = "user_001",
        target_date: Optional[str] = None,
        images: Optional[List[Tuple[bytes, str]]] = None,
        image_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        active_date = target_date or date.today().isoformat()
        history = self._load_db_history_as_contents(session_id=session_id, target_date=active_date)
        vision_extractions: List[Dict[str, Any]] = []
        clean_user_msg = message.strip()
        user_text = f"[Active Chat Date: {active_date}]\n{clean_user_msg}"

        existing_pending = self.registry.db.list_pending_actions(
            session_id=session_id, target_date=active_date, only_pending=True
        )
        if existing_pending:
            pend_brief = [{"action_id": p["action_id"], "summary": p["summary"]} for p in existing_pending]
            user_text += (
                f"\n\n[Pending Actions Awaiting Confirmation (One-Time)]:\n"
                f"{json.dumps(pend_brief, ensure_ascii=False)}"
            )

        if images:
            for idx, (img_bytes, mime) in enumerate(images, start=1):
                ext = extract_nutrition_from_image_bytes(
                    img_bytes, mime_type=mime, api_key=self.api_key, model=self.model
                )
                vision_extractions.append({"image_index": idx, **ext})
            ext_block = json.dumps(vision_extractions, ensure_ascii=False, indent=2)
            user_text = (
                f"{user_text}\n\n"
                f"[Uploaded Food Package Image Extraction Results (via Gemini Vision)]:\n{ext_block}"
            ).strip()

        history.append({"role": "user", "parts": [{"text": user_text}]})

        init_state: AgentState = {
            "session_id": session_id,
            "target_date": active_date,
            "contents": history,
            "pending_calls": [],
            "created_action_ids": [],
            "tool_trace": [],
            "citations": [],
            "step_count": 0,
            "max_steps": self.max_steps,
            "final_reply": "",
        }
        final_state = self.graph.invoke(init_state)

        self.registry.db.append_chat_message(
            session_id=session_id,
            target_date=active_date,
            role="user",
            content=clean_user_msg,
            image_names=image_names or [],
            vision_extractions=vision_extractions,
        )
        self.registry.db.append_chat_message(
            session_id=session_id,
            target_date=active_date,
            role="assistant",
            content=final_state["final_reply"],
        )

        self.registry.db.log_agent_interaction(
            session_id=session_id,
            message=clean_user_msg,
            reply=final_state["final_reply"],
            tool_trace=final_state["tool_trace"],
            citations=final_state["citations"],
            had_images=bool(images),
            vision_extractions=vision_extractions,
            entry_date=active_date,
        )

        current_pending = self.registry.db.list_pending_actions(
            session_id=session_id, target_date=active_date, only_pending=True
        )
        return {
            "session_id": session_id,
            "reply": final_state["final_reply"],
            "vision_extractions": vision_extractions,
            "tool_trace": final_state["tool_trace"],
            "citations": final_state["citations"],
            "pending_actions": current_pending,
            "model_used": self.model,
            "storage_backend": self.registry.db.backend,
        }

    def clear_session(self, session_id: str, target_date: Optional[str] = None) -> int:
        active_date = target_date or date.today().isoformat()
        return self.registry.db.clear_chat_history(session_id=session_id, target_date=active_date)
