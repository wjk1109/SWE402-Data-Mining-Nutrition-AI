"""Agent tool registry sharing unified backend Predictor, RAG pipeline, and AppDatabase."""
from __future__ import annotations

from typing import Any, Dict, List

from backend.database import AppDatabase
from backend.predictor import NutriScorePredictor
from backend.rag.pipeline import NutritionRAGPipeline
from backend.schemas import NutritionPredictRequest

TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "predict_nutriscore",
        "description": (
            "Predict the Nutri-Score grade (A=healthiest to E=least healthy) for a packaged food or drink "
            "using the trained LightGBM model. Accepts per-100g/100ml nutrition values (supports kcal or kJ, "
            "salt_g or sodium_mg). Requires at least 2 core nutrition metrics."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "product_name": {"type": "STRING", "description": "Name of the food or beverage product"},
                "pnns_groups_1": {
                    "type": "STRING",
                    "description": (
                        "Food category: Beverages, Cereals and potatoes, Composite foods, Fat and sauces, "
                        "Fish Meat Eggs, Fruits and vegetables, Milk and dairy products, Salty snacks, "
                        "Sugary snacks, or unknown"
                    ),
                },
                "energy_kcal_100g": {"type": "NUMBER", "description": "Energy in kcal per 100g/100ml"},
                "energy_kj_100g": {"type": "NUMBER", "description": "Energy in kJ per 100g/100ml (if kcal not given)"},
                "fat_100g": {"type": "NUMBER", "description": "Total fat in g per 100g/100ml"},
                "saturated_fat_100g": {"type": "NUMBER", "description": "Saturated fat in g per 100g/100ml"},
                "carbohydrates_100g": {"type": "NUMBER", "description": "Total carbohydrates in g per 100g/100ml"},
                "sugars_100g": {"type": "NUMBER", "description": "Total sugars in g per 100g/100ml"},
                "fiber_100g": {"type": "NUMBER", "description": "Dietary fiber in g per 100g/100ml"},
                "proteins_100g": {"type": "NUMBER", "description": "Proteins in g per 100g/100ml"},
                "salt_100g": {"type": "NUMBER", "description": "Salt in g per 100g/100ml"},
                "sodium_mg_100g": {"type": "NUMBER", "description": "Sodium in mg per 100g/100ml (if salt_g not given)"},
                "additives_n": {"type": "INTEGER", "description": "Number of food additives"},
                "nova_group": {"type": "INTEGER", "description": "NOVA processing group 1-4 (0 if unknown)"},
            },
            "required": ["product_name"],
        },
    },
    {
        "name": "search_nutrition_guidelines",
        "description": (
            "Retrieve authoritative nutrition guidelines and policy thresholds from the RAG knowledge base "
            "(WHO Healthy Diet / Sugars / Sodium, Ministry of Health Malaysia MDG 2020 & Healthier Choice Logo, "
            "Nutri-Score methodology & NOVA groups, UK FSA traffic light thresholds)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Specific nutrition guideline or swap question to retrieve"},
                "top_k": {"type": "INTEGER", "description": "Number of passages to retrieve (default 4)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "log_food_diary",
        "description": (
            "Log a food or drink item the user actually ate or plans to eat today into the Food Diary database, "
            "scaling per-100g values by the actual serving_size_g consumed and returning updated daily totals "
            "against WHO daily limits (25g ideal / 50g standard sugar, 5g salt, 22g saturated fat)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "product_name": {"type": "STRING", "description": "Name of the food/drink item"},
                "serving_size_g": {"type": "NUMBER", "description": "Actual portion consumed in grams or milliliters"},
                "predicted_grade": {"type": "STRING", "description": "Nutri-Score grade A, B, C, D, or E"},
                "energy_kcal_100g": {"type": "NUMBER", "description": "Energy per 100g/100ml in kcal"},
                "sugars_100g": {"type": "NUMBER", "description": "Sugars per 100g/100ml in g"},
                "saturated_fat_100g": {"type": "NUMBER", "description": "Saturated fat per 100g/100ml in g"},
                "salt_100g": {"type": "NUMBER", "description": "Salt per 100g/100ml in g"},
                "proteins_100g": {"type": "NUMBER", "description": "Proteins per 100g/100ml in g"},
                "meal_label": {
                    "type": "STRING",
                    "description": "Meal category: breakfast, lunch, dinner, snack, or unspecified",
                },
            },
            "required": [
                "product_name",
                "serving_size_g",
                "predicted_grade",
                "energy_kcal_100g",
                "sugars_100g",
                "saturated_fat_100g",
                "salt_100g",
            ],
        },
    },
    {
        "name": "save_shopping_item",
        "description": (
            "Save a recommended healthy product (e.g., Grade A/B winner) or a healthier supermarket swap "
            "into the user's Healthy Shopping List database."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "product_name": {"type": "STRING", "description": "Recommended product or healthier swap name"},
                "recommended_grade": {"type": "STRING", "description": "Nutri-Score grade (e.g. A, B, or Swap)"},
                "reason": {"type": "STRING", "description": "Short reason why this item is recommended"},
                "replaces_product": {
                    "type": "STRING",
                    "description": "Optional unhealthy product that this item replaces",
                },
            },
            "required": ["product_name", "recommended_grade", "reason"],
        },
    },
    {
        "name": "get_diary_and_shopping_list",
        "description": (
            "Read the user's current Food Diary entries (with record_id, serving_size_g, meal_label) "
            "and Healthy Shopping List items (with item_id, product_name, reason) for the active chat date. "
            "Always call this first when the user asks to view, update, or delete an existing diary or shopping record."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {},
        },
    },
    {
        "name": "request_update_food_diary",
        "description": (
            "SENSITIVE ACTION (Phase 1 — Proposal ONLY): Request one-time user permission to update an existing "
            "Food Diary entry (serving size, meal label, or product name). Does NOT execute immediately; creates a "
            "single-use pending approval that the user must explicitly confirm in a subsequent turn."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "record_id": {"type": "STRING", "description": "Exact record_id of the diary entry to update"},
                "new_serving_size_g": {"type": "NUMBER", "description": "Optional updated serving size in grams/ml"},
                "new_meal_label": {"type": "STRING", "description": "Optional updated meal label (breakfast/lunch/dinner/snack)"},
                "new_product_name": {"type": "STRING", "description": "Optional updated product name"},
            },
            "required": ["record_id"],
        },
    },
    {
        "name": "request_delete_food_diary",
        "description": (
            "SENSITIVE ACTION (Phase 1 — Proposal ONLY): Request one-time user permission to delete an existing "
            "Food Diary entry. Does NOT delete immediately; creates a single-use pending approval."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "record_id": {"type": "STRING", "description": "Exact record_id of the diary entry to delete"},
            },
            "required": ["record_id"],
        },
    },
    {
        "name": "request_update_shopping_item",
        "description": (
            "SENSITIVE ACTION (Phase 1 — Proposal ONLY): Request one-time user permission to update an existing "
            "Healthy Shopping List item. Does NOT execute immediately; creates a single-use pending approval."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Exact item_id of the shopping list item to update"},
                "new_product_name": {"type": "STRING", "description": "Optional updated product name"},
                "new_recommended_grade": {"type": "STRING", "description": "Optional updated Nutri-Score grade"},
                "new_reason": {"type": "STRING", "description": "Optional updated recommendation reason"},
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "request_delete_shopping_item",
        "description": (
            "SENSITIVE ACTION (Phase 1 — Proposal ONLY): Request one-time user permission to delete an existing "
            "Healthy Shopping List item. Does NOT delete immediately; creates a single-use pending approval."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Exact item_id of the shopping list item to delete"},
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "confirm_pending_action",
        "description": (
            "SENSITIVE ACTION (Phase 2 — One-Time Execution): Execute or reject a previously created pending "
            "update/delete action ONLY AFTER the user explicitly replies to approve or reject it in a NEW turn. "
            "Each approval is strictly one-time and cannot be reused for subsequent updates or deletions."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action_id": {"type": "STRING", "description": "The pending action_id awaiting user confirmation"},
                "approve": {"type": "BOOLEAN", "description": "True if user explicitly approved; False if user rejected/cancelled"},
            },
            "required": ["action_id", "approve"],
        },
    },
]

class NutritionToolRegistry:
    def __init__(
        self,
        predictor: NutriScorePredictor,
        rag: NutritionRAGPipeline,
        db: AppDatabase,
    ) -> None:
        self.predictor = predictor
        self.rag = rag
        self.db = db

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        session_id: str,
        target_date: str | None = None,
        created_this_turn: set[str] | None = None,
    ) -> Dict[str, Any]:
        if tool_name == "predict_nutriscore":
            clean_args = {k: v for k, v in args.items() if v is not None}
            try:
                req = NutritionPredictRequest(**clean_args)
                res = self.predictor.predict(req).model_dump()
                self.db.log_prediction(clean_args, res, entry_date=target_date)
                return res
            except Exception as exc:
                return {"error": str(exc)}

        if tool_name == "search_nutrition_guidelines":
            query = str(args.get("query", "")).strip()
            top_k = max(1, min(int(args.get("top_k", 4)), 6))
            hits = self.rag.retrieve(query, top_k=top_k)
            return {
                "query": query,
                "vector_backend": self.rag.store.backend,
                "passages": [
                    {
                        "source_file": h["source_file"],
                        "section": h["section"],
                        "similarity": h["score"],
                        "text": h["text"],
                    }
                    for h in hits
                ],
            }

        if tool_name == "log_food_diary":
            return self.db.log_diary_entry(
                session_id=session_id,
                product_name=str(args["product_name"]),
                serving_size_g=float(args["serving_size_g"]),
                predicted_grade=str(args["predicted_grade"]),
                energy_kcal_100g=float(args["energy_kcal_100g"]),
                sugars_100g=float(args["sugars_100g"]),
                saturated_fat_100g=float(args["saturated_fat_100g"]),
                salt_100g=float(args["salt_100g"]),
                proteins_100g=float(args.get("proteins_100g", 0.0)),
                meal_label=str(args.get("meal_label", "unspecified")),
                entry_date=target_date,
            )

        if tool_name == "save_shopping_item":
            return self.db.save_shopping_item(
                session_id=session_id,
                product_name=str(args["product_name"]),
                recommended_grade=str(args["recommended_grade"]),
                reason=str(args["reason"]),
                replaces_product=args.get("replaces_product"),
                entry_date=target_date,
            )

        if tool_name == "get_diary_and_shopping_list":
            diary_entries = self.db.list_diary(session_id=session_id, target_date=target_date)
            shop_items = self.db.list_shopping_items(session_id=session_id, target_date=target_date)
            return {
                "date": target_date,
                "food_diary_entries": diary_entries,
                "shopping_list_items": shop_items,
                "daily_summary": self.db.get_daily_summary(session_id=session_id, target_date=target_date),
            }

        if tool_name == "request_update_food_diary":
            rid = str(args["record_id"])
            entry = self.db.get_diary_entry(rid)
            if not entry:
                return {"error": f"Food diary entry '{rid}' not found."}
            changes = []
            params: Dict[str, Any] = {}
            if args.get("new_serving_size_g") is not None:
                params["new_serving_size_g"] = float(args["new_serving_size_g"])
                changes.append(f"serving {entry['serving_size_g']}g -> {params['new_serving_size_g']}g")
            if args.get("new_meal_label") is not None:
                params["new_meal_label"] = str(args["new_meal_label"])
                changes.append(f"meal '{entry.get('meal_label')}' -> '{params['new_meal_label']}'")
            if args.get("new_product_name") is not None:
                params["new_product_name"] = str(args["new_product_name"])
                changes.append(f"name '{entry['product_name']}' -> '{params['new_product_name']}'")
            if not changes:
                return {"error": "Please specify at least one field to update."}
            summary = f"Update Food Diary '{entry['product_name']}' ({rid}, {entry['date']}): {', '.join(changes)}"
            act = self.db.create_pending_action(
                session_id=session_id,
                target_date=entry["date"],
                action_type="update_food_diary",
                target_id=rid,
                params=params,
                summary=summary,
            )
            if created_this_turn is not None:
                created_this_turn.add(act["action_id"])
            return {
                "status": "awaiting_user_confirmation",
                "action_id": act["action_id"],
                "summary": summary,
                "instruction": "STOP and ask the user for explicit one-time confirmation before calling confirm_pending_action.",
            }

        if tool_name == "request_delete_food_diary":
            rid = str(args["record_id"])
            entry = self.db.get_diary_entry(rid)
            if not entry:
                return {"error": f"Food diary entry '{rid}' not found."}
            summary = f"Delete Food Diary '{entry['product_name']}' ({entry['serving_size_g']}g, {rid}, {entry['date']})"
            act = self.db.create_pending_action(
                session_id=session_id,
                target_date=entry["date"],
                action_type="delete_food_diary",
                target_id=rid,
                params={},
                summary=summary,
            )
            if created_this_turn is not None:
                created_this_turn.add(act["action_id"])
            return {
                "status": "awaiting_user_confirmation",
                "action_id": act["action_id"],
                "summary": summary,
                "instruction": "STOP and ask the user for explicit one-time confirmation before calling confirm_pending_action.",
            }

        if tool_name == "request_update_shopping_item":
            iid = str(args["item_id"])
            item = self.db.get_shopping_item(iid)
            if not item:
                return {"error": f"Shopping list item '{iid}' not found."}
            changes = []
            params = {}
            if args.get("new_product_name") is not None:
                params["new_product_name"] = str(args["new_product_name"])
                changes.append(f"name '{item['product_name']}' -> '{params['new_product_name']}'")
            if args.get("new_recommended_grade") is not None:
                params["new_recommended_grade"] = str(args["new_recommended_grade"])
                changes.append(f"grade '{item['recommended_grade']}' -> '{params['new_recommended_grade']}'")
            if args.get("new_reason") is not None:
                params["new_reason"] = str(args["new_reason"])
                changes.append("updated reason")
            if not changes:
                return {"error": "Please specify at least one field to update."}
            summary = f"Update Shopping List '{item['product_name']}' ({iid}, {item.get('date')}): {', '.join(changes)}"
            act = self.db.create_pending_action(
                session_id=session_id,
                target_date=item.get("date") or target_date or "",
                action_type="update_shopping_item",
                target_id=iid,
                params=params,
                summary=summary,
            )
            if created_this_turn is not None:
                created_this_turn.add(act["action_id"])
            return {
                "status": "awaiting_user_confirmation",
                "action_id": act["action_id"],
                "summary": summary,
                "instruction": "STOP and ask the user for explicit one-time confirmation before calling confirm_pending_action.",
            }

        if tool_name == "request_delete_shopping_item":
            iid = str(args["item_id"])
            item = self.db.get_shopping_item(iid)
            if not item:
                return {"error": f"Shopping list item '{iid}' not found."}
            summary = f"Delete Shopping List item '{item['product_name']}' ({iid}, {item.get('date')})"
            act = self.db.create_pending_action(
                session_id=session_id,
                target_date=item.get("date") or target_date or "",
                action_type="delete_shopping_item",
                target_id=iid,
                params={},
                summary=summary,
            )
            if created_this_turn is not None:
                created_this_turn.add(act["action_id"])
            return {
                "status": "awaiting_user_confirmation",
                "action_id": act["action_id"],
                "summary": summary,
                "instruction": "STOP and ask the user for explicit one-time confirmation before calling confirm_pending_action.",
            }

        if tool_name == "confirm_pending_action":
            aid = str(args["action_id"])
            approve = bool(args["approve"])
            # Backend guard: prevent self-confirming an action created in the same turn
            if created_this_turn is not None and aid in created_this_turn:
                return {
                    "error": (
                        "BLOCKED: Cannot self-confirm an action created in the same turn. "
                        "Stop now and ask the user to explicitly confirm or reject it first."
                    )
                }
            return self.db.resolve_pending_action(action_id=aid, approve=approve)

        return {"error": f"Unknown tool: {tool_name}"}
