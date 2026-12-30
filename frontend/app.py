"""Streamlit Frontend for the Supermarket Food Nutrition AI Advisor.

Run locally from the repository root:
    streamlit run frontend/app.py
"""
from __future__ import annotations

import calendar
import os
from collections import defaultdict
from datetime import date
from typing import Any, Dict, List, Set

import pandas as pd
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="NutriScore AI — Supermarket Food Nutrition Advisor",
    page_icon="🥗",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

def api_get(path: str, params: Dict[str, Any] | None = None, timeout: int = 15):
    return requests.get(f"{API_BASE}{path}", params=params, timeout=timeout)

def api_post(path: str, json_body: Dict[str, Any] | None = None, timeout: int = 90):
    return requests.post(f"{API_BASE}{path}", json=json_body, timeout=timeout)

def api_delete(path: str, params: Dict[str, Any] | None = None, timeout: int = 15):
    return requests.delete(f"{API_BASE}{path}", params=params, timeout=timeout)

def render_limit_bar(label: str, current_val: float, limit_val: float, unit: str, pct: float) -> None:
    """Render a progress bar that stays blue within WHO limits and turns red when exceeded (>100%)."""
    exceeded = pct > 100.0
    fill_pct = min(max(pct, 0.0), 100.0)
    bar_color = "#DC2626" if exceeded else "#2563EB"
    status_html = (
        f"<span style='color:#DC2626;font-weight:700;'>{current_val}{unit} / {limit_val}{unit} ({pct}% — Exceeded)</span>"
        if exceeded
        else f"<span style='color:#374151;font-weight:600;'>{current_val}{unit} / {limit_val}{unit} ({pct}%)</span>"
    )
    st.markdown(
        f"""
        <div style="margin-bottom:14px;">
            <div style="display:flex;justify-content:space-between;font-size:14px;margin-bottom:5px;">
                <span style="font-weight:600;">{label}</span>
                {status_html}
            </div>
            <div style="width:100%;height:10px;background-color:#E5E7EB;border-radius:999px;overflow:hidden;">
                <div style="width:{fill_pct:.1f}%;height:100%;background-color:{bar_color};border-radius:999px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_chat_calendar(recorded_dates: Set[str], active_date_iso: str, today_d: date) -> None:
    """Render an interactive monthly calendar inside an expander to pick today or past chat days."""
    if "cal_year" not in st.session_state:
        st.session_state.cal_year = today_d.year
    if "cal_month" not in st.session_state:
        st.session_state.cal_month = today_d.month

    y = st.session_state.cal_year
    m = st.session_state.cal_month

    nav1, nav2, nav3, nav4 = st.columns([1, 2.5, 1, 1.2])
    if nav1.button("◀ Prev", key="cal_prev", use_container_width=True):
        if m == 1:
            st.session_state.cal_year = y - 1
            st.session_state.cal_month = 12
        else:
            st.session_state.cal_month = m - 1
        st.rerun()

    nav2.markdown(
        f"<div style='text-align:center;font-weight:700;font-size:16px;padding-top:6px;'>"
        f"{calendar.month_name[m]} {y}</div>",
        unsafe_allow_html=True,
    )

    if nav3.button("Next ▶", key="cal_next", use_container_width=True):
        if m == 12:
            st.session_state.cal_year = y + 1
            st.session_state.cal_month = 1
        else:
            st.session_state.cal_month = m + 1
        st.rerun()

    if nav4.button("Today", key="cal_today", use_container_width=True):
        st.session_state.cal_year = today_d.year
        st.session_state.cal_month = today_d.month
        st.session_state.active_chat_date = today_d.isoformat()
        st.rerun()

    hdr_cols = st.columns(7)
    for col, day_name in zip(hdr_cols, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        col.markdown(
            f"<div style='text-align:center;font-weight:600;font-size:12px;color:#6B7280;'>{day_name}</div>",
            unsafe_allow_html=True,
        )

    weeks = calendar.monthcalendar(y, m)
    for week in weeks:
        cols = st.columns(7)
        for col, day_num in zip(cols, week):
            if day_num == 0:
                col.write("")
                continue
            cell_d = date(y, m, day_num)
            cell_iso = cell_d.isoformat()
            is_today = cell_d == today_d
            is_future = cell_d > today_d
            has_chat = cell_iso in recorded_dates
            is_active = cell_iso == active_date_iso

            if has_chat:
                label = f"💬 {day_num}"
            elif is_today:
                label = f"★ {day_num}"
            else:
                label = str(day_num)

            btn_type = "primary" if is_active else "secondary"
            if col.button(
                label,
                key=f"cal_day_{cell_iso}",
                type=btn_type,
                disabled=is_future,
                use_container_width=True,
            ):
                st.session_state.active_chat_date = cell_iso
                st.rerun()

    if recorded_dates:
        rec_sorted = sorted(recorded_dates, reverse=True)
        st.caption(
            "Legend: `💬` = Date with saved chat history | `★` = Today | Highlighted = Active chat  \n"
            "Dates with saved chats: " + ", ".join(f"`{d}`" for d in rec_sorted[:10])
        )
    else:
        st.caption("Legend: `💬` = Date with saved chat history | `★` = Today | No saved chats yet.")

with st.sidebar:
    st.title("🥗 NutriScore AI")

    session_id = st.text_input("User Session ID", value="user_001")

    st.divider()
    st.subheader("Service Status")
    try:
        h = api_get("/health", timeout=5)
        if h.status_code == 200:
            hd = h.json()
            st.success("API Online")
            st.caption(
                f"- Prediction Model: {'✅' if hd.get('model_loaded') else '❌'}\n"
                f"- RAG Knowledge Base: {'✅' if hd.get('rag_ready') else '❌'}\n"
                f"- AI Agent: {'✅' if hd.get('agent_ready') else '❌'}\n"
                f"- Database Backend: `{hd.get('database_backend')}`"
            )
        else:
            st.warning(f"API returned HTTP {h.status_code}")
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the backend API. Please ensure the FastAPI server is running.")
    except Exception as exc:
        st.error(f"Health check failed: {exc}")

    st.divider()
    st.subheader("Nutri-Score Guide")
    st.markdown(
        """
        - 🟢 **A**: Highest nutritional quality
        - 🟢 **B**: Good nutritional quality
        - 🟡 **C**: Moderate (consume in moderation)
        - 🟠 **D**: Low nutritional quality (limit intake)
        - 🔴 **E**: High sugar / fat / salt risk
        """
    )

st.title("🥗 Supermarket Food Nutrition AI Advisor")

tab_chat, tab_diary, tab_history = st.tabs(
    [
        "💬 AI Nutrition Advisor",
        "📓 Food Diary & Shopping List",
        "📊 Database History",
    ]
)

today_date = date.today()
today_iso = today_date.isoformat()

if st.session_state.get("last_seen_today") != today_iso:
    st.session_state.last_seen_today = today_iso
    st.session_state.active_chat_date = today_iso
if "active_chat_date" not in st.session_state:
    st.session_state.active_chat_date = today_iso
if "live_thumbs" not in st.session_state:
    st.session_state.live_thumbs = {}

with tab_chat:
    active_chat_date: str = st.session_state.active_chat_date

    persisted_messages: List[Dict[str, Any]] = []
    recorded_chat_dates: Set[str] = set()
    pending_actions: List[Dict[str, Any]] = []
    chat_backend_ok = True
    try:
        ch_resp = api_get(
            "/agent/chat-history",
            params={"session_id": session_id, "target_date": active_chat_date},
            timeout=10,
        )
        if ch_resp.status_code == 200:
            ch_data = ch_resp.json()
            persisted_messages = ch_data.get("messages", [])
            recorded_chat_dates = set(ch_data.get("available_dates", []))
        pa_resp = api_get(
            "/agent/pending-actions",
            params={"session_id": session_id, "target_date": active_chat_date},
            timeout=10,
        )
        if pa_resp.status_code == 200:
            pending_actions = pa_resp.json().get("pending_actions", [])
    except requests.exceptions.ConnectionError:
        chat_backend_ok = False

    head_l, head_r = st.columns([5, 1])
    day_badge = "Today" if active_chat_date == today_iso else active_chat_date
    head_l.subheader(f"Chat with the AI Nutrition Advisor — `{day_badge}`")

    if head_r.button("Clear Day's Chat", use_container_width=True):
        try:
            api_delete(
                f"/agent/session/{session_id}",
                params={"target_date": active_chat_date},
                timeout=10,
            )
            st.session_state.live_thumbs.pop((session_id, active_chat_date), None)
        except Exception:
            pass
        st.rerun()

    cal_label = (
        f"📅 Chat Calendar — Active Date: {active_chat_date} "
        f"({'Today' if active_chat_date == today_iso else 'Past Day'} | {len(recorded_chat_dates)} saved day(s))"
    )
    with st.expander(cal_label, expanded=False):
        render_chat_calendar(recorded_chat_dates, active_chat_date, today_date)

    if active_chat_date != today_iso:
        st.info(
            f"Viewing & chatting in past date **`{active_chat_date}`** — "
            f"any food diary entries or shopping list items added here will be recorded under **`{active_chat_date}`**."
        )

    chat_box = st.container(height=430, border=True)
    with chat_box:
        if not chat_backend_ok:
            st.error("Cannot reach the backend API. Please start the FastAPI server first.")
        elif not persisted_messages:
            st.info(
                f"No chat messages for `{active_chat_date}` yet. Ask a nutrition question, enter label values, "
                "compare products, or click the attachment icon (bottom-left of the input bar below) to upload a label photo."
            )
        else:
            thumbs_map = st.session_state.live_thumbs.get((session_id, active_chat_date), {})
            for idx, msg in enumerate(persisted_messages):
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user":
                        live_imgs = thumbs_map.get(msg.get("msg_id")) or thumbs_map.get(idx)
                        if live_imgs:
                            img_cols = st.columns(min(len(live_imgs), 4))
                            for col, im in zip(img_cols, live_imgs):
                                col.image(im["bytes"], caption=im["name"], width=140)
                        elif msg.get("image_names"):
                            st.caption("📷 Attached photo(s): " + ", ".join(f"`{n}`" for n in msg["image_names"]))
                    st.markdown(msg["content"])

    if pending_actions:
        for act in pending_actions:
            aid = act["action_id"]
            with st.container(border=True):
                st.warning(
                    f"⚠️ **One-Time Permission Required (`{aid}`)**  \n"
                    f"{act['summary']}  \n"
                    f"*Approval applies to this action only. You can click below or reply 'Yes / Cancel' in chat.*"
                )
                b_ok, b_no, _ = st.columns([1.2, 1.2, 3])
                if b_ok.button("✅ Approve Once", key=f"approve_{aid}", type="primary", use_container_width=True):
                    r = api_post(f"/agent/pending-actions/{aid}/resolve", {"approve": True}, timeout=15)
                    if r.status_code != 200:
                        st.error(f"Approval failed: {r.text[:200]}")
                    st.rerun()
                if b_no.button("❌ Reject", key=f"reject_{aid}", use_container_width=True):
                    r = api_post(f"/agent/pending-actions/{aid}/resolve", {"approve": False}, timeout=15)
                    if r.status_code != 200:
                        st.error(f"Rejection failed: {r.text[:200]}")
                    st.rerun()

    prompt_val = st.chat_input(
        f"Message AI Advisor for {active_chat_date} (attach label photo via bottom-left icon)...",
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
        key="advisor_chat_input",
    )

    if prompt_val is not None:
        raw_text = (prompt_val.text or "").strip()
        attached_files = list(prompt_val.files or [])

        if raw_text or attached_files:
            actual_msg = (
                raw_text
                or "Please read the nutrition label from the uploaded image, predict its Nutri-Score grade, and provide dietary advice."
            )
            img_records = [
                {"name": f.name, "type": f.type or "image/png", "bytes": f.getvalue()}
                for f in attached_files
            ]
            if img_records:
                day_key = (session_id, active_chat_date)
                st.session_state.live_thumbs.setdefault(day_key, {})[len(persisted_messages)] = img_records

            with chat_box:
                with st.chat_message("user"):
                    if img_records:
                        img_cols = st.columns(min(len(img_records), 4))
                        for col, im in zip(img_cols, img_records):
                            col.image(im["bytes"], caption=im["name"], width=140)
                    st.markdown(actual_msg)

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing and consulting nutrition guidelines..."):
                        try:
                            if img_records:
                                files_payload = [
                                    ("files", (im["name"], im["bytes"], im["type"]))
                                    for im in img_records
                                ]
                                resp = requests.post(
                                    f"{API_BASE}/agent/chat-with-image",
                                    data={
                                        "message": actual_msg,
                                        "session_id": session_id,
                                        "target_date": active_chat_date,
                                    },
                                    files=files_payload,
                                    timeout=160,
                                )
                            else:
                                resp = api_post(
                                    "/agent/chat",
                                    {
                                        "session_id": session_id,
                                        "message": actual_msg,
                                        "target_date": active_chat_date,
                                    },
                                    timeout=160,
                                )

                            if resp.status_code == 200:
                                st.rerun()
                            else:
                                st.error(f"Backend error (HTTP {resp.status_code}): {resp.text[:300]}")
                        except requests.exceptions.ConnectionError:
                            st.error("Cannot reach the backend API. Please start the FastAPI server first.")
                        except Exception as exc:
                            st.error(f"Request failed: {exc}")

with tab_diary:
    st.subheader(f"Food Diary & Healthy Shopping List (Session: `{session_id}`)")

    with st.container(height=540, border=True):
        try:
            d_init = api_get("/diary", params={"session_id": session_id})
            s_resp = api_get("/shopping-list", params={"session_id": session_id})

            if d_init.status_code == 200 and s_resp.status_code == 200:
                diary_init = d_init.json()
                shop_data = s_resp.json()

                all_dates = sorted(
                    set(diary_init.get("available_dates", []))
                    | set(shop_data.get("available_dates", []))
                    | {today_iso},
                    reverse=True,
                )

                ctrl_l, ctrl_r = st.columns([2, 1])
                selected_date = ctrl_l.selectbox(
                    "Select Date for Daily Nutrition Summary",
                    options=all_dates,
                    index=0,
                    format_func=lambda d: f"{d} (Today)" if d == today_iso else d,
                    key="diary_selected_date",
                )
                if ctrl_r.button("🔄 Refresh Records", use_container_width=True):
                    st.rerun()

                if selected_date == diary_init.get("selected_date"):
                    diary_data = diary_init
                else:
                    d_sel = api_get("/diary", params={"session_id": session_id, "target_date": selected_date})
                    diary_data = d_sel.json() if d_sel.status_code == 200 else diary_init

                summary = diary_data["summary"]
                totals = summary["totals"]
                pcts = summary["who_limit_progress_pct"]
                day_tag = "Today's" if selected_date == today_iso else f"{selected_date}"

                st.caption(
                    f"Storage Backend: `{diary_data['storage_backend']}` | "
                    f"Summary Date: `{selected_date}` ({summary['items_logged_today']} logged food diary entries)"
                )
                k1, k2, k3, k4 = st.columns(4)
                k1.metric(f"{day_tag} Calories", f"{totals['energy_kcal']} kcal")
                k2.metric(f"{day_tag} Sugars", f"{totals['sugars_g']} g", f"{pcts['sugar_vs_25g_ideal_pct']}% of 25g ideal")
                k3.metric(f"{day_tag} Saturated Fat", f"{totals['saturated_fat_g']} g", f"{pcts['sat_fat_vs_22g_limit_pct']}% of 22g limit")
                k4.metric(f"{day_tag} Salt", f"{totals['salt_g']} g", f"{pcts['salt_vs_5g_limit_pct']}% of 5g limit")

                st.markdown(f"#### WHO Daily Limit Progress (`{selected_date}` — based on Logged Food Diary Entries)")
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    render_limit_bar(
                        "Sugars vs. WHO Ideal Limit (25g/day)",
                        totals["sugars_g"],
                        25,
                        "g",
                        pcts["sugar_vs_25g_ideal_pct"],
                    )
                    render_limit_bar(
                        "Sugars vs. WHO Standard Limit (50g/day)",
                        totals["sugars_g"],
                        50,
                        "g",
                        pcts["sugar_vs_50g_standard_pct"],
                    )
                with p_col2:
                    render_limit_bar(
                        "Salt vs. WHO Daily Limit (5g/day)",
                        totals["salt_g"],
                        5,
                        "g",
                        pcts["salt_vs_5g_limit_pct"],
                    )
                    render_limit_bar(
                        "Saturated Fat vs. WHO Limit (22g/day)",
                        totals["saturated_fat_g"],
                        22,
                        "g",
                        pcts["sat_fat_vs_22g_limit_pct"],
                    )

                st.divider()
                col_d, col_s = st.columns(2)

                with col_d:
                    st.markdown("#### 🍽️ Logged Food Diary Entries (By Day)")
                    entries = diary_data.get("entries", [])
                    if not entries:
                        st.info("No food diary entries yet. Ask the AI Nutrition Advisor to log a meal or food item.")
                    else:
                        diary_by_day: Dict[str, list] = defaultdict(list)
                        for e in entries:
                            d_key = e.get("date") or str(e.get("timestamp", ""))[:10] or "Unknown"
                            diary_by_day[d_key].append(e)

                        for d_key in sorted(diary_by_day.keys(), reverse=True):
                            day_entries = diary_by_day[d_key]
                            d_kcal = round(sum(x["intake"]["energy_kcal"] for x in day_entries), 1)
                            d_sugar = round(sum(x["intake"]["sugars_g"] for x in day_entries), 2)
                            label_today = " (Today)" if d_key == today_iso else ""
                            exp_title = f"📅 {d_key}{label_today} — {len(day_entries)} item(s) | {d_kcal} kcal, {d_sugar}g sugars"
                            with st.expander(exp_title, expanded=(d_key == selected_date)):
                                for e in day_entries:
                                    inc = e["intake"]
                                    meal_tag = f" | Meal: `{e.get('meal_label', 'unspecified')}`" if e.get("meal_label") else ""
                                    with st.container(border=True):
                                        top_l, top_r = st.columns([4, 1])
                                        top_l.markdown(
                                            f"**{e['product_name']}** (`Grade {e['predicted_grade']}`) — **{e['serving_size_g']}g**{meal_tag}\n\n"
                                            f"Energy `{inc['energy_kcal']} kcal` | Sugars `{inc['sugars_g']}g` | "
                                            f"Sat. Fat `{inc['saturated_fat_g']}g` | Salt `{inc['salt_g']}g`"
                                        )
                                        if top_r.button("Delete", key=f"del_{e['record_id']}"):
                                            api_delete(f"/diary/{e['record_id']}")
                                            st.rerun()

                with col_s:
                    st.markdown("#### 🛒 Healthy Shopping List (By Day)")
                    items = shop_data.get("items", [])
                    if not items:
                        st.info("No saved shopping items yet. Ask the AI Nutrition Advisor to save a healthy recommendation.")
                    else:
                        shop_by_day: Dict[str, list] = defaultdict(list)
                        for it in items:
                            d_key = it.get("date") or str(it.get("timestamp", ""))[:10] or "Unknown"
                            shop_by_day[d_key].append(it)

                        for d_key in sorted(shop_by_day.keys(), reverse=True):
                            day_items = shop_by_day[d_key]
                            label_today = " (Today)" if d_key == today_iso else ""
                            exp_title = f"📅 {d_key}{label_today} — {len(day_items)} item(s)"
                            with st.expander(exp_title, expanded=(d_key == selected_date)):
                                for it in day_items:
                                    with st.container(border=True):
                                        top_l, top_r = st.columns([4, 1])
                                        rep = f" (Replaces: {it['replaces_product']})" if it.get("replaces_product") else ""
                                        top_l.markdown(
                                            f"**{it['product_name']}** (`Grade {it['recommended_grade']}`){rep}\n\n"
                                            f"{it['reason']}"
                                        )
                                        if top_r.button("Delete", key=f"del_{it['item_id']}"):
                                            api_delete(f"/shopping-list/{it['item_id']}")
                                            st.rerun()
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend API. Please start the FastAPI server first.")

with tab_history:
    st.subheader("Application Logs & Audit History (Persisted By Day)")

    with st.container(height=540, border=True):
        try:
            h_resp = api_get("/history", params={"limit": 200})
            if h_resp.status_code == 200:
                hist = h_resp.json()
                st.caption(f"Active Database Backend: `{hist['storage_backend']}`")

                st.markdown("#### 1. Recent Predictions (`predictions`)")
                preds = hist.get("predictions", [])
                if not preds:
                    st.info("No prediction logs yet.")
                else:
                    preds_by_day: Dict[str, list] = defaultdict(list)
                    for p in preds:
                        d_key = p.get("date") or str(p.get("timestamp", ""))[:10] or "Unknown"
                        preds_by_day[d_key].append(p)

                    for d_key in sorted(preds_by_day.keys(), reverse=True):
                        day_preds = preds_by_day[d_key]
                        label_today = " (Today)" if d_key == today_iso else ""
                        with st.expander(
                            f"📅 {d_key}{label_today} — {len(day_preds)} prediction(s)",
                            expanded=(d_key == today_iso),
                        ):
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "Timestamp": p["timestamp"],
                                            "Product": p.get("product_name") or "-",
                                            "Predicted Grade": p["predicted_grade"],
                                            "Confidence": p["confidence"],
                                            "Warnings": len(p.get("warnings", [])),
                                            "Imputed Fields": len(p.get("imputed_fields", [])),
                                        }
                                        for p in day_preds
                                    ]
                                ),
                                use_container_width=True,
                            )

                st.divider()

                st.markdown("#### 2. Recent Agent Interactions (`agent_logs`)")
                alogs = hist.get("agent_logs", [])
                if not alogs:
                    st.info("No agent interaction logs yet.")
                else:
                    alogs_by_day: Dict[str, list] = defaultdict(list)
                    for a in alogs:
                        d_key = a.get("date") or str(a.get("timestamp", ""))[:10] or "Unknown"
                        alogs_by_day[d_key].append(a)

                    for d_key in sorted(alogs_by_day.keys(), reverse=True):
                        day_alogs = alogs_by_day[d_key]
                        label_today = " (Today)" if d_key == today_iso else ""
                        with st.expander(
                            f"📅 {d_key}{label_today} — {len(day_alogs)} agent interaction(s)",
                            expanded=(d_key == today_iso),
                        ):
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "Timestamp": a["timestamp"],
                                            "Session": a["session_id"],
                                            "Has Image": a.get("had_images", False),
                                            "User Request": a["user_message"][:80],
                                            "Tools Called": ", ".join(a.get("tools_called", [])) or "(none)",
                                            "Citations": ", ".join(a.get("citations", [])) or "-",
                                        }
                                        for a in day_alogs
                                    ]
                                ),
                                use_container_width=True,
                            )
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend API. Please start the FastAPI server first.")
