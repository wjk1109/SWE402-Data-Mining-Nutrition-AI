"""Unified application database layer: MongoDB (primary) with seamless local JSON fallback.

Persists:
- food_diary: consumed meals & WHO daily progress
- shopping_list: saved healthy products / swaps
- predictions: all /predict requests and predictions
- qa_history: all /ask RAG requests and cited answers
- agent_logs: all /agent/chat requests, tool traces, and replies
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

WHO_LIMITS = {
    "sugar_ideal_g": 25.0,
    "sugar_standard_g": 50.0,
    "salt_g": 5.0,
    "saturated_fat_g": 22.0,
    "energy_kcal": 2000.0,
}

BACKEND_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_DIR = BACKEND_ROOT / "local_store"

class AppDatabase:
    def __init__(self, local_dir: Path = DEFAULT_LOCAL_DIR) -> None:
        self.local_dir = local_dir
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.backend = "local"
        self._db = None
        self._try_connect_mongo()

    def _try_connect_mongo(self) -> None:
        uri = os.getenv("MONGODB_URI", "").strip()
        db_name = os.getenv("MONGODB_DB", "food_nutrition_ai").strip()
        if not uri:
            return
        try:
            from pymongo import MongoClient

            client = MongoClient(uri, serverSelectionTimeoutMS=2000)
            client.admin.command("ping")
            self._db = client[db_name]
            self.backend = "mongodb"
        except Exception:
            self._db = None
            self.backend = "local"

    def _local_path(self, col: str) -> Path:
        return self.local_dir / f"{col}.json"

    def _read_local(self, col: str) -> List[Dict[str, Any]]:
        p = self._local_path(col)
        if not p.exists():
            return []
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_local(self, col: str, items: List[Dict[str, Any]]) -> None:
        with open(self._local_path(col), "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)

    def _insert(self, col: str, doc: Dict[str, Any]) -> None:
        if self.backend == "mongodb" and self._db is not None:
            self._db[col].insert_one(dict(doc))
        else:
            items = self._read_local(col)
            items.append(doc)
            self._write_local(col, items)

    def _find(self, col: str, query: Optional[Dict[str, Any]] = None, limit: int = 50) -> List[Dict[str, Any]]:
        q = query or {}
        if self.backend == "mongodb" and self._db is not None:
            cursor = self._db[col].find(q, {"_id": 0}).sort("timestamp", -1).limit(limit)
            return list(cursor)
        items = self._read_local(col)
        for k, v in q.items():
            items = [x for x in items if x.get(k) == v]
        return list(reversed(items))[:limit]

    def _delete_by_key(self, col: str, key: str, value: str) -> bool:
        if self.backend == "mongodb" and self._db is not None:
            res = self._db[col].delete_one({key: value})
            return res.deleted_count > 0
        items = self._read_local(col)
        new_items = [x for x in items if x.get(key) != value]
        if len(new_items) == len(items):
            return False
        self._write_local(col, new_items)
        return True

    def log_diary_entry(
        self,
        session_id: str,
        product_name: str,
        serving_size_g: float,
        predicted_grade: str,
        energy_kcal_100g: float,
        sugars_100g: float,
        saturated_fat_100g: float,
        salt_100g: float,
        proteins_100g: float = 0.0,
        meal_label: str = "unspecified",
        entry_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        record_date = entry_date or date.today().isoformat()
        factor = float(serving_size_g) / 100.0
        entry = {
            "record_id": f"diary_{uuid.uuid4().hex[:8]}",
            "session_id": session_id,
            "date": record_date,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "meal_label": meal_label,
            "product_name": product_name,
            "serving_size_g": round(float(serving_size_g), 1),
            "predicted_grade": predicted_grade.upper(),
            "intake": {
                "energy_kcal": round(energy_kcal_100g * factor, 1),
                "sugars_g": round(sugars_100g * factor, 2),
                "saturated_fat_g": round(saturated_fat_100g * factor, 2),
                "salt_g": round(salt_100g * factor, 3),
                "proteins_g": round(proteins_100g * factor, 2),
            },
        }
        self._insert("food_diary", entry)
        summary = self.get_daily_summary(session_id=session_id, target_date=record_date)
        return {
            "status": "logged",
            "storage_backend": self.backend,
            "entry": entry,
            "today_summary": summary,
        }

    def list_diary(self, session_id: Optional[str] = None, target_date: Optional[str] = None) -> List[Dict[str, Any]]:
        q: Dict[str, Any] = {}
        if session_id:
            q["session_id"] = session_id
        if target_date:
            q["date"] = target_date
        entries = self._find("food_diary", q, limit=300)
        for e in entries:
            if not e.get("date") and e.get("timestamp"):
                e["date"] = str(e["timestamp"])[:10]
        return entries

    def delete_diary_entry(self, record_id: str) -> bool:
        return self._delete_by_key("food_diary", "record_id", record_id)

    def get_diary_entry(self, record_id: str) -> Optional[Dict[str, Any]]:
        if self.backend == "mongodb" and self._db is not None:
            return self._db["food_diary"].find_one({"record_id": record_id}, {"_id": 0})
        for x in self._read_local("food_diary"):
            if x.get("record_id") == record_id:
                return x
        return None

    def update_diary_entry(
        self,
        record_id: str,
        new_serving_size_g: Optional[float] = None,
        new_meal_label: Optional[str] = None,
        new_product_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        entry = self.get_diary_entry(record_id)
        if not entry:
            return None

        updated = dict(entry)
        updated["intake"] = dict(entry["intake"])
        if new_product_name is not None and str(new_product_name).strip():
            updated["product_name"] = str(new_product_name).strip()
        if new_meal_label is not None and str(new_meal_label).strip():
            updated["meal_label"] = str(new_meal_label).strip()
        if new_serving_size_g is not None and float(new_serving_size_g) > 0:
            old_serv = float(entry["serving_size_g"]) or 100.0
            ratio = float(new_serving_size_g) / old_serv
            updated["serving_size_g"] = round(float(new_serving_size_g), 1)
            updated["intake"] = {
                "energy_kcal": round(entry["intake"]["energy_kcal"] * ratio, 1),
                "sugars_g": round(entry["intake"]["sugars_g"] * ratio, 2),
                "saturated_fat_g": round(entry["intake"]["saturated_fat_g"] * ratio, 2),
                "salt_g": round(entry["intake"]["salt_g"] * ratio, 3),
                "proteins_g": round(entry["intake"]["proteins_g"] * ratio, 2),
            }
        updated["updated_at"] = datetime.now().isoformat(timespec="seconds")

        if self.backend == "mongodb" and self._db is not None:
            self._db["food_diary"].replace_one({"record_id": record_id}, dict(updated))
        else:
            items = self._read_local("food_diary")
            items = [updated if x.get("record_id") == record_id else x for x in items]
            self._write_local("food_diary", items)
        return updated

    def get_daily_summary(self, session_id: str, target_date: Optional[str] = None) -> Dict[str, Any]:
        d = target_date or date.today().isoformat()
        entries = self.list_diary(session_id=session_id, target_date=d)
        tot_kcal = round(sum(e["intake"]["energy_kcal"] for e in entries), 1)
        tot_sugar = round(sum(e["intake"]["sugars_g"] for e in entries), 2)
        tot_sat = round(sum(e["intake"]["saturated_fat_g"] for e in entries), 2)
        tot_salt = round(sum(e["intake"]["salt_g"] for e in entries), 3)
        tot_prot = round(sum(e["intake"]["proteins_g"] for e in entries), 2)
        return {
            "date": d,
            "items_logged_today": len(entries),
            "totals": {
                "energy_kcal": tot_kcal,
                "sugars_g": tot_sugar,
                "saturated_fat_g": tot_sat,
                "salt_g": tot_salt,
                "proteins_g": tot_prot,
            },
            "who_limit_progress_pct": {
                "sugar_vs_25g_ideal_pct": round(tot_sugar / WHO_LIMITS["sugar_ideal_g"] * 100, 1),
                "sugar_vs_50g_standard_pct": round(tot_sugar / WHO_LIMITS["sugar_standard_g"] * 100, 1),
                "salt_vs_5g_limit_pct": round(tot_salt / WHO_LIMITS["salt_g"] * 100, 1),
                "sat_fat_vs_22g_limit_pct": round(tot_sat / WHO_LIMITS["saturated_fat_g"] * 100, 1),
            },
        }

    def save_shopping_item(
        self,
        session_id: str,
        product_name: str,
        recommended_grade: str,
        reason: str,
        replaces_product: Optional[str] = None,
        entry_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        record_date = entry_date or date.today().isoformat()
        item = {
            "item_id": f"shop_{uuid.uuid4().hex[:8]}",
            "session_id": session_id,
            "date": record_date,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "product_name": product_name,
            "recommended_grade": recommended_grade.upper(),
            "reason": reason,
            "replaces_product": replaces_product,
        }
        self._insert("shopping_list", item)
        return {"status": "saved", "storage_backend": self.backend, "item": item}

    def list_shopping_items(
        self, session_id: Optional[str] = None, target_date: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        q: Dict[str, Any] = {}
        if session_id:
            q["session_id"] = session_id
        if target_date:
            q["date"] = target_date
        items = self._find("shopping_list", q, limit=300)
        for it in items:
            if not it.get("date") and it.get("timestamp"):
                it["date"] = str(it["timestamp"])[:10]
        return items

    def delete_shopping_item(self, item_id: str) -> bool:
        return self._delete_by_key("shopping_list", "item_id", item_id)

    def get_shopping_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        if self.backend == "mongodb" and self._db is not None:
            return self._db["shopping_list"].find_one({"item_id": item_id}, {"_id": 0})
        for x in self._read_local("shopping_list"):
            if x.get("item_id") == item_id:
                return x
        return None

    def update_shopping_item(
        self,
        item_id: str,
        new_product_name: Optional[str] = None,
        new_recommended_grade: Optional[str] = None,
        new_reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        item = self.get_shopping_item(item_id)
        if not item:
            return None

        updated = dict(item)
        if new_product_name is not None and str(new_product_name).strip():
            updated["product_name"] = str(new_product_name).strip()
        if new_recommended_grade is not None and str(new_recommended_grade).strip():
            updated["recommended_grade"] = str(new_recommended_grade).strip().upper()
        if new_reason is not None and str(new_reason).strip():
            updated["reason"] = str(new_reason).strip()
        updated["updated_at"] = datetime.now().isoformat(timespec="seconds")

        if self.backend == "mongodb" and self._db is not None:
            self._db["shopping_list"].replace_one({"item_id": item_id}, dict(updated))
        else:
            items = self._read_local("shopping_list")
            items = [updated if x.get("item_id") == item_id else x for x in items]
            self._write_local("shopping_list", items)
        return updated

    def create_pending_action(
        self,
        session_id: str,
        target_date: str,
        action_type: str,
        target_id: str,
        params: Dict[str, Any],
        summary: str,
    ) -> Dict[str, Any]:
        action = {
            "action_id": f"act_{uuid.uuid4().hex[:8]}",
            "session_id": session_id,
            "date": target_date,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "action_type": action_type,
            "target_id": target_id,
            "params": params,
            "summary": summary,
            "status": "pending",
        }
        self._insert("pending_actions", action)
        return action

    def get_pending_action(self, action_id: str) -> Optional[Dict[str, Any]]:
        if self.backend == "mongodb" and self._db is not None:
            return self._db["pending_actions"].find_one({"action_id": action_id}, {"_id": 0})
        for x in self._read_local("pending_actions"):
            if x.get("action_id") == action_id:
                return x
        return None

    def list_pending_actions(
        self, session_id: str, target_date: Optional[str] = None, only_pending: bool = True
    ) -> List[Dict[str, Any]]:
        q: Dict[str, Any] = {"session_id": session_id}
        if target_date:
            q["date"] = target_date
        if only_pending:
            q["status"] = "pending"
        return self._find("pending_actions", q, limit=50)

    def _set_pending_status(self, action_id: str, status: str) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        if self.backend == "mongodb" and self._db is not None:
            self._db["pending_actions"].update_one(
                {"action_id": action_id}, {"$set": {"status": status, "resolved_at": now}}
            )
        else:
            items = self._read_local("pending_actions")
            for x in items:
                if x.get("action_id") == action_id:
                    x["status"] = status
                    x["resolved_at"] = now
            self._write_local("pending_actions", items)

    def resolve_pending_action(self, action_id: str, approve: bool) -> Dict[str, Any]:
        """Execute or reject a single-use pending action. Once resolved, it can NEVER be reused."""
        act = self.get_pending_action(action_id)
        if not act:
            return {"error": f"Pending action '{action_id}' not found."}
        if act.get("status") != "pending":
            return {
                "error": (
                    f"Action '{action_id}' was already {act.get('status')}. "
                    "Approval is strictly one-time; request a new confirmation for any further change."
                )
            }

        if not approve:
            self._set_pending_status(action_id, "rejected")
            return {
                "status": "rejected",
                "action_id": action_id,
                "summary": act["summary"],
                "message": "Action cancelled by user. No records were modified.",
            }

        # Consume one-time permission before executing mutation
        self._set_pending_status(action_id, "executed")
        atype = act["action_type"]
        tid = act["target_id"]
        params = act.get("params") or {}
        sess = act["session_id"]
        tdate = act["date"]

        if atype == "delete_food_diary":
            ok = self.delete_diary_entry(tid)
            return {
                "status": "executed" if ok else "not_found",
                "action_id": action_id,
                "action_type": atype,
                "summary": act["summary"],
                "updated_daily_summary": self.get_daily_summary(session_id=sess, target_date=tdate),
            }

        if atype == "update_food_diary":
            updated = self.update_diary_entry(
                record_id=tid,
                new_serving_size_g=params.get("new_serving_size_g"),
                new_meal_label=params.get("new_meal_label"),
                new_product_name=params.get("new_product_name"),
            )
            return {
                "status": "executed" if updated else "not_found",
                "action_id": action_id,
                "action_type": atype,
                "summary": act["summary"],
                "updated_entry": updated,
                "updated_daily_summary": self.get_daily_summary(session_id=sess, target_date=tdate),
            }

        if atype == "delete_shopping_item":
            ok = self.delete_shopping_item(tid)
            return {
                "status": "executed" if ok else "not_found",
                "action_id": action_id,
                "action_type": atype,
                "summary": act["summary"],
            }

        if atype == "update_shopping_item":
            updated = self.update_shopping_item(
                item_id=tid,
                new_product_name=params.get("new_product_name"),
                new_recommended_grade=params.get("new_recommended_grade"),
                new_reason=params.get("new_reason"),
            )
            return {
                "status": "executed" if updated else "not_found",
                "action_id": action_id,
                "action_type": atype,
                "summary": act["summary"],
                "updated_item": updated,
            }

        return {"error": f"Unsupported action_type: {atype}"}

    def append_chat_message(
        self,
        session_id: str,
        target_date: str,
        role: str,
        content: str,
        image_names: Optional[List[str]] = None,
        vision_extractions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        msg = {
            "msg_id": f"msg_{uuid.uuid4().hex[:8]}",
            "session_id": session_id,
            "date": target_date,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "role": role,
            "content": content,
            "image_names": image_names or [],
            "vision_extractions": vision_extractions or [],
        }
        self._insert("chat_history", msg)
        return msg

    def list_chat_history(self, session_id: str, target_date: str) -> List[Dict[str, Any]]:
        q = {"session_id": session_id, "date": target_date}
        if self.backend == "mongodb" and self._db is not None:
            cursor = self._db["chat_history"].find(q, {"_id": 0}).sort("timestamp", 1)
            return list(cursor)
        items = self._read_local("chat_history")
        return [x for x in items if x.get("session_id") == session_id and x.get("date") == target_date]

    def list_chat_dates(self, session_id: str) -> List[str]:
        if self.backend == "mongodb" and self._db is not None:
            dates = self._db["chat_history"].distinct("date", {"session_id": session_id})
            return sorted((d for d in dates if d), reverse=True)
        items = self._read_local("chat_history")
        dates = {x.get("date") for x in items if x.get("session_id") == session_id and x.get("date")}
        return sorted(dates, reverse=True)

    def clear_chat_history(self, session_id: str, target_date: str) -> int:
        if self.backend == "mongodb" and self._db is not None:
            res = self._db["chat_history"].delete_many({"session_id": session_id, "date": target_date})
            return int(res.deleted_count)
        items = self._read_local("chat_history")
        kept = [x for x in items if not (x.get("session_id") == session_id and x.get("date") == target_date)]
        removed = len(items) - len(kept)
        self._write_local("chat_history", kept)
        return removed

    def log_prediction(
        self,
        request_data: Dict[str, Any],
        response_data: Dict[str, Any],
        entry_date: Optional[str] = None,
    ) -> None:
        self._insert(
            "predictions",
            {
                "log_id": f"pred_{uuid.uuid4().hex[:8]}",
                "date": entry_date or date.today().isoformat(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "product_name": response_data.get("product_name"),
                "predicted_grade": response_data.get("predicted_grade"),
                "confidence": response_data.get("confidence"),
                "request": request_data,
                "warnings": response_data.get("warnings", []),
                "imputed_fields": response_data.get("imputed_fields", []),
            },
        )

    def log_qa(self, question: str, answer: str, citations: List[Dict[str, Any]]) -> None:
        self._insert(
            "qa_history",
            {
                "log_id": f"qa_{uuid.uuid4().hex[:8]}",
                "date": date.today().isoformat(),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "question": question,
                "answer": answer,
                "citations": [c.get("source_file") for c in citations],
            },
        )

    def log_agent_interaction(
        self,
        session_id: str,
        message: str,
        reply: str,
        tool_trace: List[Dict[str, Any]],
        citations: List[str],
        had_images: bool = False,
        vision_extractions: Optional[List[Dict[str, Any]]] = None,
        entry_date: Optional[str] = None,
    ) -> None:
        self._insert(
            "agent_logs",
            {
                "log_id": f"agt_{uuid.uuid4().hex[:8]}",
                "date": entry_date or date.today().isoformat(),
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "user_message": message,
                "had_images": had_images,
                "vision_extractions": vision_extractions or [],
                "tools_called": [t.get("tool") for t in tool_trace],
                "tool_trace": tool_trace,
                "citations": citations,
                "agent_reply": reply,
            },
        )

    def get_history(self, limit: int = 200) -> Dict[str, Any]:
        preds = self._find("predictions", limit=limit)
        qas = self._find("qa_history", limit=limit)
        alogs = self._find("agent_logs", limit=limit)
        for lst in (preds, qas, alogs):
            for rec in lst:
                if not rec.get("date") and rec.get("timestamp"):
                    rec["date"] = str(rec["timestamp"])[:10]
        return {
            "storage_backend": self.backend,
            "predictions": preds,
            "qa_history": qas,
            "agent_logs": alogs,
        }
