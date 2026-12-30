"""Gemini Vision nutrition label extractor with per-serving -> per-100g normalization & retry."""
from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any, Dict, Optional

import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

VISION_PROMPT = """You are a precise nutrition-label OCR & data extraction assistant.
Inspect the provided food packaging image and return ONLY a valid JSON object (no markdown fences, no commentary) with this exact schema:
{
  "is_nutrition_label": true or false,
  "extraction_confidence": "high" | "medium" | "low",
  "product_name": string or null,
  "pnns_groups_1": one of ["Beverages", "Cereals and potatoes", "Composite foods", "Fat and sauces", "Fish Meat Eggs", "Fruits and vegetables", "Milk and dairy products", "Salty snacks", "Sugary snacks", "unknown"],
  "basis": "per_100g" | "per_100ml" | "per_serving" | "unknown",
  "serving_size_g": number or null,
  "energy_kcal": number or null,
  "energy_kj": number or null,
  "fat_g": number or null,
  "saturated_fat_g": number or null,
  "carbohydrates_g": number or null,
  "sugars_g": number or null,
  "fiber_g": number or null,
  "proteins_g": number or null,
  "salt_g": number or null,
  "sodium_mg": number or null,
  "nova_group_estimate": integer 1-4 or null (only if ingredients list is visible),
  "unclear_fields": [list of field names that were unreadable or missing],
  "notes": short string explaining any ambiguity or if image is not a nutrition label
}

Rules:
- If BOTH per-100g/100ml and per-serving columns are shown on the label, ALWAYS extract the per-100g/100ml column and set basis="per_100g" (or "per_100ml"), while still recording serving_size_g if shown.
- If ONLY per-serving values are shown, extract them, set basis="per_serving", and record serving_size_g.
- Never invent numbers that are not visible in the image; set unseen fields to null.
- Double-check decimal points carefully (e.g., 10.6g vs 106g).
"""

def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)

def _scale_to_per_100g(extracted: Dict[str, Any]) -> Dict[str, Any]:
    basis = (extracted.get("basis") or "unknown").lower()
    serving_g = extracted.get("serving_size_g")
    scale = 1.0
    scaled_from_serving = False

    if basis == "per_serving" and serving_g and float(serving_g) > 0:
        scale = 100.0 / float(serving_g)
        scaled_from_serving = True

    def _scaled(key: str) -> Optional[float]:
        v = extracted.get(key)
        if v is None:
            return None
        return round(float(v) * scale, 3)

    per_100g = {
        "product_name": extracted.get("product_name"),
        "pnns_groups_1": extracted.get("pnns_groups_1") or "unknown",
        "energy_kcal_100g": _scaled("energy_kcal"),
        "energy_kj_100g": _scaled("energy_kj"),
        "fat_100g": _scaled("fat_g"),
        "saturated_fat_100g": _scaled("saturated_fat_g"),
        "carbohydrates_100g": _scaled("carbohydrates_g"),
        "sugars_100g": _scaled("sugars_g"),
        "fiber_100g": _scaled("fiber_g"),
        "proteins_100g": _scaled("proteins_g"),
        "salt_100g": _scaled("salt_g"),
        "sodium_mg_100g": _scaled("sodium_mg"),
        "nova_group": extracted.get("nova_group_estimate"),
    }
    per_100g_clean = {k: v for k, v in per_100g.items() if v is not None}

    core_count = sum(
        k in per_100g_clean
        for k in [
            "energy_kcal_100g",
            "energy_kj_100g",
            "sugars_100g",
            "saturated_fat_100g",
            "fat_100g",
            "salt_100g",
            "sodium_mg_100g",
            "proteins_100g",
        ]
    )

    return {
        "is_nutrition_label": bool(extracted.get("is_nutrition_label", False)),
        "extraction_confidence": extracted.get("extraction_confidence", "low"),
        "basis_detected": basis,
        "serving_size_g": serving_g,
        "scaled_from_serving": scaled_from_serving,
        "core_fields_found": core_count,
        "ready_for_prediction": bool(extracted.get("is_nutrition_label", False)) and core_count >= 2,
        "nutrition_per_100g": per_100g_clean,
        "unclear_fields": extracted.get("unclear_fields") or [],
        "notes": extracted.get("notes") or "",
    }

def extract_nutrition_from_image_bytes(
    image_bytes: bytes,
    mime_type: str = "image/png",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    mdl = (model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
    if not key or key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is not configured in environment / .env")

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": VISION_PROMPT},
                    {"inlineData": {"mimeType": mime_type, "data": b64}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 700},
    }
    candidates = [mdl, "gemini-flash-lite-latest", "gemini-flash-latest"]
    resp = None
    last_err = ""
    for attempt in range(4):
        cur_mdl = candidates[min(attempt, len(candidates) - 1)] if attempt >= 1 else mdl
        url = f"{GEMINI_API_BASE}/models/{cur_mdl}:generateContent?key={key}"
        try:
            resp = requests.post(url, json=payload, timeout=(10, 45))
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_err = f"(network timeout/error on {cur_mdl}): {exc}"
            resp = None
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            break
        if resp.status_code == 200:
            break
        last_err = f"({resp.status_code} on {cur_mdl}): {resp.text[:300]}"
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 * (attempt + 1))
            continue
        break
    if resp is None or resp.status_code != 200:
        raise RuntimeError(f"Gemini Vision failed {last_err}")

    raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    extracted = _parse_json_object(raw_text)
    return _scale_to_per_100g(extracted)
