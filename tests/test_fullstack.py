"""End-to-end integration test for NutriScore AI (Backend, Vision, RAG, Agent, Database, and Frontend syntax)."""
from __future__ import annotations

import io
import json
import py_compile
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.main import app

def make_label_png() -> bytes:
    img = Image.new("RGB", (420, 260), "white")
    d = ImageDraw.Draw(img)
    lines = [
        "PLAIN ROLLED OATS (Per 100g)",
        "Energy: 370 kcal",
        "Total Fat: 7.0 g",
        "Saturated Fat: 1.2 g",
        "Carbohydrates: 60.0 g",
        "Sugars: 1.1 g",
        "Dietary Fiber: 10.0 g",
        "Proteins: 13.0 g",
        "Salt: 0.01 g",
        "Ingredients: 100% Wholegrain Rolled Oats",
    ]
    y = 14
    for line in lines:
        d.text((16, y), line, fill="black")
        y += 23
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def main():
    py_compile.compile(str(ROOT / "frontend" / "app.py"), doraise=True)
    print("Frontend syntax check (frontend/app.py): OK")

    store = ROOT / "backend" / "local_store"
    if store.exists():
        for p in store.glob("*.json"):
            p.unlink()

    with TestClient(app) as client:
        print("GET / ->", client.get("/").json())
        print("GET /health ->", client.get("/health").json())

        p_resp = client.post(
            "/predict",
            json={
                "product_name": "Chocolate Hazelnut Spread",
                "pnns_groups_1": "Sugary snacks",
                "energy_kcal_100g": 539,
                "fat_100g": 30.9,
                "saturated_fat_100g": 10.6,
                "carbohydrates_100g": 57.5,
                "sugars_100g": 56.3,
                "fiber_100g": 3.4,
                "proteins_100g": 6.3,
                "salt_100g": 0.11,
                "additives_n": 1,
                "nova_group": 4,
            },
        )
        assert p_resp.status_code == 200
        print("POST /predict ->", p_resp.json()["predicted_grade"], p_resp.json()["confidence"])

        a_resp = client.post(
            "/ask",
            json={"question": "What are the WHO daily sugar and salt limits?", "top_k": 3},
        )
        assert a_resp.status_code == 200
        print("POST /ask -> HTTP 200 | Citations:", [c["source_file"] for c in a_resp.json()["citations"]])

        png = make_label_png()
        v_resp = client.post(
            "/vision/extract",
            files=[("files", ("oats_label.png", png, "image/png"))],
        )
        assert v_resp.status_code == 200
        ext = v_resp.json()["extractions"][0]
        print("POST /vision/extract -> ready:", ext["ready_for_prediction"], "| conf:", ext["extraction_confidence"])

        ag_resp = client.post(
            "/agent/chat-with-image",
            data={
                "session_id": "fullstack_test",
                "message": "Please read this rolled oats label, evaluate its Nutri-Score, log 50g for breakfast to today's food diary, and add it to my healthy shopping list.",
            },
            files=[("files", ("oats_label.png", png, "image/png"))],
        )
        assert ag_resp.status_code == 200
        ag = ag_resp.json()
        print("POST /agent/chat-with-image -> Tools:", [t["tool"] for t in ag["tool_trace"]])

        diary = client.get("/diary", params={"session_id": "fullstack_test"}).json()
        shop = client.get("/shopping-list", params={"session_id": "fullstack_test"}).json()
        hist = client.get("/history", params={"limit": 10}).json()
        print("GET /diary -> items:", len(diary["entries"]), "| totals:", json.dumps(diary["summary"]["totals"]))
        print("GET /shopping-list -> items:", len(shop["items"]))
        print(
            "GET /history -> predictions:", len(hist["predictions"]),
            "| qa:", len(hist["qa_history"]),
            "| agent_logs:", len(hist["agent_logs"]),
        )
        assert len(diary["entries"]) >= 1
        assert len(shop["items"]) >= 1
        assert len(hist["predictions"]) >= 1
        assert len(hist["qa_history"]) >= 1
        assert len(hist["agent_logs"]) >= 1
        print("\nALL FULL-STACK INTEGRATION CHECKS PASSED!")

if __name__ == "__main__":
    main()
