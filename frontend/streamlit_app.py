"""ORBIT AI — Gemini-Style Unified AI Workspace.

Runs purely as a thin presentation layer talking to FastAPI via OrbitAPIClient.
All routing (RAG over uploaded documents, web research, article writing, task/email
automation, memory recall, and external connectors) happens dynamically behind the scenes.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parents[1])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import frontend.api_client as _api_client_mod  # noqa: E402

if not hasattr(_api_client_mod.OrbitAPIClient, "list_connectors"):
    _api_client_mod = importlib.reload(_api_client_mod)

OrbitAPIClient = _api_client_mod.OrbitAPIClient
OrbitAPIError = _api_client_mod.OrbitAPIError


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "api_base_url": os.environ.get("ORBIT_API_BASE_URL", "http://127.0.0.1:8000"),
        "user_id": "default_user",
        "active_session_id": f"chat_{uuid4().hex[:8]}",
        "messages": [],
        "pending_approval": None,
        "indexed_upload_keys": set(),
        "reasoning_effort": "auto",
        "show_chat_search": False,
        "chat_search_query": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _client(timeout_seconds: float = 120.0) -> OrbitAPIClient:
    return OrbitAPIClient(
        base_url=st.session_state["api_base_url"],
        timeout_seconds=timeout_seconds,
    )


def _safe(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    try:
        return fn(*args, **kwargs), None
    except OrbitAPIError as exc:
        return None, exc.message


def _auto_ingest_files(client: OrbitAPIClient, uid: str, uploaded_files: list[Any]) -> list[str]:
    """Automatically upload and index newly attached files with zero manual parameters."""
    ingested_names: list[str] = []
    for f in uploaded_files:
        raw = f.getvalue()
        dedup_key = f"{uid}:{f.name}:{len(raw)}"
        if dedup_key not in st.session_state["indexed_upload_keys"]:
            res, err = _safe(
                client.upload_document,
                user_id=uid,
                filename=f.name,
                file_bytes=raw,
            )
            if err:
                st.error(f"Could not process '{f.name}': {err}")
                continue
            if res is not None:
                st.session_state["indexed_upload_keys"].add(dedup_key)
        ingested_names.append(f.name)
    return ingested_names


def _inject_gemini_theme(*, is_empty: bool) -> None:
    """Apply Gemini-inspired midnight canvas, sleek sidebar nav, and pill composer styling."""
    hero_spacing = (
        """
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 820px !important;
        }
        .orbit-hero-wrap {
            margin-top: 9vh;
            margin-bottom: 1.4rem;
            text-align: center;
        }
        """
        if is_empty
        else """
        .block-container {
            padding-top: 1.2rem !important;
            padding-bottom: 5.5rem !important;
            max-width: 820px !important;
        }
        """
    )

    st.markdown(
        f"""
        <style>
        /* Deep midnight Gemini radial background */
        .stApp {{
            background: radial-gradient(ellipse 85% 60% at 52% 42%, #111936 0%, #0d101c 56%, #0a0c12 100%) !important;
            color: #e8eaed;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Gemini charcoal left sidebar */
        section[data-testid="stSidebar"] {{
            background-color: #1b1c1f !important;
            border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 0.9rem !important;
            padding-bottom: 0.8rem !important;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"] {{
            background: transparent !important;
            border: none !important;
            border-radius: 999px !important;
            color: #d7dbe2 !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.42rem 0.85rem !important;
            font-size: 0.91rem !important;
            transition: background 0.15s ease;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
            background: rgba(255, 255, 255, 0.08) !important;
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stPopover"] > div > button {{
            background: transparent !important;
            border: none !important;
            border-radius: 999px !important;
            color: #d7dbe2 !important;
            justify-content: flex-start !important;
            padding: 0.42rem 0.85rem !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stPopover"] > div > button:hover {{
            background: rgba(255, 255, 255, 0.08) !important;
        }}

        /* Top selector pill */
        div[data-testid="stSelectbox"] > div > div {{
            background-color: rgba(28, 31, 43, 0.85) !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            border-radius: 999px !important;
            color: #e8eaed !important;
            min-height: 36px !important;
        }}

        /* Quick starter pills */
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] {{
            background: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 999px !important;
            color: #dce1ea !important;
            font-size: 0.88rem !important;
        }}
        div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {{
            background: rgba(138, 180, 248, 0.14) !important;
            border-color: rgba(138, 180, 248, 0.35) !important;
            color: #ffffff !important;
        }}

        /* Pill-shaped Gemini chat input */
        [data-testid="stChatInput"] > div {{
            background-color: #1e2026 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 26px !important;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.38) !important;
        }}
        [data-testid="stBottom"] {{
            background: transparent !important;
        }}

        .orbit-emblem {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 54px;
            height: 54px;
            border-radius: 50%;
            background: radial-gradient(circle at 35% 35%, #8ab4f8 0%, #4c8bf5 55%, #1d356e 100%);
            box-shadow: 0 0 36px rgba(76, 139, 245, 0.45);
            font-size: 1.55rem;
            color: #ffffff;
            margin-bottom: 0.9rem;
        }}
        .orbit-hero-title {{
            font-size: 2.05rem;
            font-weight: 500;
            letter-spacing: -0.02em;
            color: #f1f3f4;
            margin: 0 0 0.45rem 0;
        }}
        .orbit-hero-sub {{
            font-size: 0.96rem;
            color: #9aa0a6;
            margin: 0 auto 1.2rem auto;
            max-width: 560px;
        }}
        .orbit-section-label {{
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #9aa0a6;
            padding: 0.2rem 0.6rem;
            margin-top: 0.3rem;
        }}
        {hero_spacing}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Clean Gemini-style Modal Dialogs for Library, Tasks, Memory, Connectors, MCP & Usage
# ------------------------------------------------------------------
@st.dialog("Library — Documents & Knowledge Base", width="large")
def _open_library_dialog(client: OrbitAPIClient, uid: str) -> None:
    st.caption("Upload PDF, TXT, or Markdown files — ORBIT indexes them in cloud/vector memory automatically.")
    uploads = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="lib_modal_uploader",
    )
    if uploads:
        newly = _auto_ingest_files(client, uid, list(uploads))
        if newly:
            st.success(f"Indexed: {', '.join(newly)}")

    docs, err = _safe(client.list_documents, uid)
    if err:
        st.info("Connect the backend service to browse and manage uploaded documents.")
        return
    st.divider()
    if docs:
        for doc in docs:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"**📄 {doc['filename']}**")
                c1.caption(
                    f"Type: {str(doc.get('file_type', '')).upper()} · Pages: {doc.get('page_count', 1)} · Chunks: {doc.get('chunk_count', 0)}"
                )
                if c2.button("Delete", key=f"lib_rm_{doc['doc_id']}", width="stretch"):
                    _safe(client.delete_document, uid, doc["doc_id"])
                    st.rerun()
    else:
        st.caption("No uploaded documents yet. Drop a file here or directly in the chat bar.")


@st.dialog("Scheduled & Tasks", width="large")
def _open_tasks_dialog(client: OrbitAPIClient, uid: str) -> None:
    action_state, err = _safe(client.get_action_state, uid)
    if err:
        st.info("Connect the backend service to inspect tasks and email drafts.")
        return

    tasks = (action_state or {}).get("tasks", [])
    drafts = (action_state or {}).get("email_drafts", [])
    st.markdown("#### Action Items & Reminders")
    if tasks:
        for t in tasks:
            with st.container(border=True):
                tc1, tc2 = st.columns([5, 1.5])
                done_mark = "✅ " if t["status"] == "completed" else "🕒 "
                tc1.markdown(f"**{done_mark}{t['title']}**")
                due = t.get("due_date") or "No due date"
                tc1.caption(f"Priority: {t.get('priority', 'medium')} · Due: {due} · Status: {t['status']}")
                if t["status"] != "completed" and tc2.button("Complete", key=f"dlg_done_{t['task_id']}", width="stretch"):
                    _safe(
                        client.update_task_status,
                        user_id=uid,
                        task_id=t["task_id"],
                        status="completed",
                    )
                    st.rerun()
    else:
        st.caption("No tasks yet. Ask ORBIT in chat to schedule a reminder or task.")

    if drafts:
        st.divider()
        st.markdown("#### Prepared Email Drafts")
        for d in drafts[:8]:
            with st.container(border=True):
                st.markdown(f"**To:** {d.get('recipient', '')} — **{d.get('subject', '')}**")
                st.caption(f"Status: {d.get('status', 'pending')}")


@st.dialog("Remembered Context", width="large")
def _open_memory_dialog(client: OrbitAPIClient, uid: str) -> None:
    st.caption("Durable preferences, projects, and facts learned across conversations.")
    memories, err = _safe(client.list_memories, uid)
    if err:
        st.info("Connect the backend service to inspect saved memories.")
        return
    if memories:
        for mem in memories[:25]:
            with st.container(border=True):
                mc1, mc2 = st.columns([5, 1])
                mc1.write(mem["content"])
                mc1.caption(f"Category: {mem.get('category', 'fact')}")
                if mc2.button("Remove", key=f"dlg_mem_{mem['memory_id']}", width="stretch"):
                    _safe(client.delete_memory, uid, mem["memory_id"])
                    st.rerun()
    else:
        st.caption("Nothing saved yet. Tell ORBIT about your projects or preferences in chat.")


@st.dialog("MCP Servers & Tools", width="large")
def _open_mcp_dialog(client: OrbitAPIClient) -> None:
    servers, err = _safe(client.list_mcp_servers)
    if err or servers is None:
        st.info("Connect the backend service to inspect registered MCP servers.")
        return
    for srv in servers:
        with st.container(border=True):
            st.markdown(f"**`{srv['name']}`** ({srv.get('transport', 'in_process')})")
            st.caption(srv.get("description", ""))
            tools = srv.get("allowed_tools") or []
            if tools:
                st.caption("Tools: " + ", ".join(f"`{t}`" for t in tools))


@st.dialog("Connected Apps & Services", width="large")
def _open_connectors_dialog(client: OrbitAPIClient, uid: str) -> None:
    connectors, err = _safe(client.list_connectors, uid)
    if err or connectors is None:
        st.info("Connect the backend service to manage Gmail, Google Calendar, Google Drive, GitHub, and Notion.")
        return

    st.caption(
        "Connect your personal apps so ORBIT can read context and automate tasks. "
        "Any external write (sending emails, creating events, opening issues, or creating pages) still pauses for your explicit approval."
    )
    icons = {
        "gmail": "✉️",
        "google_calendar": "📅",
        "google_drive": "🗂️",
        "github": "🐙",
        "notion": "📝",
    }

    for conn in connectors:
        cid = conn["connector_id"]
        icon = icons.get(cid, "🔌")
        configured = bool(conn.get("configured", False))
        enabled = bool(conn.get("enabled", False))
        badge = "🟢 Active" if (configured and enabled) else ("⏸️ Paused" if configured else "⚪ Not connected")

        with st.container(border=True):
            c_info, c_ctrl = st.columns([4, 1.5])
            c_info.markdown(f"**{icon} {conn['name']}** &nbsp;·&nbsp; {conn.get('category', '')} &nbsp; {badge}")
            c_info.caption(conn.get("description", ""))

            if configured:
                new_state = c_ctrl.toggle(
                    "Active",
                    value=enabled,
                    key=f"conn_toggle_{cid}",
                )
                if new_state != enabled:
                    _, terr = _safe(client.toggle_connector, cid, user_id=uid, enabled=new_state)
                    if terr:
                        st.error(terr)
                    else:
                        st.rerun()

            masked = conn.get("masked_values") or {}
            if masked:
                preview = " · ".join(f"{k}: `{v}`" for k, v in masked.items())
                st.caption(f"Saved: {preview}")

            with st.expander("Configure credentials" if not configured else "Update / test connection", expanded=not configured and cid == "github"):
                if conn.get("setup_hint"):
                    st.caption(conn["setup_hint"])

                form_vals: dict[str, str] = {}
                for f in conn.get("fields", []):
                    fkey = f["key"]
                    is_sec = bool(f.get("is_secret", False))
                    form_vals[fkey] = st.text_input(
                        f["label"],
                        value="" if is_sec else str(masked.get(fkey, "")),
                        type="password" if is_sec else "default",
                        placeholder=f.get("placeholder", ""),
                        help=f.get("help_text") or None,
                        key=f"conn_in_{cid}_{fkey}",
                    )

                b1, b2, b3 = st.columns(3)
                if b1.button("Connect & Verify", key=f"conn_save_{cid}", type="primary", width="stretch"):
                    payload_vals = {k: v for k, v in form_vals.items() if v.strip()}
                    res, cerr = _safe(
                        client.connect_service,
                        cid,
                        user_id=uid,
                        values=payload_vals,
                        enabled=True,
                        verify=True,
                    )
                    if cerr:
                        st.error(cerr)
                    else:
                        test_info = (res or {}).get("test") or {}
                        if test_info.get("ok"):
                            st.success(f"Connected ({test_info.get('account_label') or conn['name']}).")
                        elif test_info:
                            st.warning(test_info.get("message", "Saved, but verification failed."))
                        else:
                            st.info("Saved configuration.")

                if configured and b2.button("Test", key=f"conn_test_{cid}", width="stretch"):
                    tres, terr = _safe(client.test_connector, cid, user_id=uid)
                    if terr:
                        st.error(terr)
                    elif tres and tres.get("ok"):
                        st.success(f"Verified: {tres.get('account_label') or conn['name']}")
                    elif tres:
                        st.error(tres.get("message", "Test failed."))

                if configured and b3.button("Disconnect", key=f"conn_del_{cid}", width="stretch"):
                    _, derr = _safe(client.disconnect_service, cid, user_id=uid)
                    if derr:
                        st.error(derr)
                    else:
                        st.rerun()


@st.dialog("Profile & API Usage", width="large")
def _open_usage_profile_dialog(client: OrbitAPIClient, uid: str) -> None:
    prof, err = _safe(client.get_usage_profile, uid)
    execs, _ = _safe(client.list_execution_metrics, user_id=uid, limit=15)

    if err or not prof:
        st.info("Connect the backend service to view live token usage and daily limits.")
        return

    h1, h2 = st.columns([4, 1])
    h1.markdown(
        f"**Account:** `{prof.get('user_id', uid)}` &nbsp;·&nbsp; "
        f"**Provider:** `{prof.get('provider', 'groq').upper()}` &nbsp;·&nbsp; "
        f"**Date:** `{prof.get('date', '')}`"
    )
    h1.caption("Usage telemetry is saved in PostgreSQL and persists across server reloads.")
    if h2.button("Refresh", width="stretch"):
        st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("API Requests Today", f"{prof.get('requests_today', 0)}")
    k2.metric("Tokens Today", f"{prof.get('tokens_today', 0):,}")
    k3.metric("Est. Cost Today", f"${prof.get('estimated_cost_today_usd', 0.0):.5f}")
    k4.metric("Active Model", prof.get("default_model", "").split("/")[-1])

    models = prof.get("models", [])
    if models:
        st.divider()
        st.markdown("#### Daily Quotas & Rate Limits")
        for m in models:
            tpd = m.get("daily_token_limit")
            tpm = m.get("tpm_limit")
            used = int(m.get("tokens_today", 0))
            reqs = int(m.get("requests_today", 0))
            cost = float(m.get("estimated_cost_usd", 0.0))
            rem = m.get("remaining_tokens_today")

            with st.container(border=True):
                c_left, c_right = st.columns([3, 2])
                pct = (used / tpd * 100.0) if (tpd and tpd > 0) else 0.0
                badge = "🟢 Healthy" if pct < 60 else ("🟡 Moderate" if pct < 85 else "🔴 Near Limit")
                c_left.markdown(f"**`{m['model']}`** &nbsp; {badge}")
                c_right.markdown(
                    f"<div style='text-align:right;font-size:0.88em;'>Requests: <b>{reqs}</b> · Cost: <b>${cost:.5f}</b></div>",
                    unsafe_allow_html=True,
                )

                limit_str = f"{tpd:,} TPD" if tpd else "Unlimited TPD"
                tpm_str = f"{tpm:,} TPM" if tpm else "—"
                rem_str = f"{rem:,} remaining" if rem is not None else "No daily cap"
                st.caption(
                    f"Tokens Used: **{used:,}** / {limit_str} ({pct:.1f}%) · Rate Cap: {tpm_str} · {rem_str}"
                )
                if tpd and tpd > 0:
                    st.progress(min(1.0, used / tpd))

        chart_rows = {
            m["model"].split("/")[-1]: int(m.get("tokens_today", 0))
            for m in models
            if int(m.get("tokens_today", 0)) > 0
        }
        if chart_rows:
            st.markdown("#### Token Distribution by Model")
            st.bar_chart(chart_rows)

    if execs:
        st.markdown("#### Recent Request Activity")
        st.dataframe(
            [
                {
                    "Agent": e.get("agent_name"),
                    "Model": str(e.get("model_used", "")).split("/")[-1],
                    "Status": e.get("status"),
                    "Latency (ms)": round(float(e.get("duration_ms", 0.0)), 0),
                    "Tokens": int(e.get("estimated_tokens", 0)),
                    "Cost ($)": round(float(e.get("estimated_cost_usd", 0.0)), 5),
                }
                for e in execs
            ],
            width="stretch",
            hide_index=True,
        )


def _render_sidebar(client: OrbitAPIClient) -> list[dict[str, Any]]:
    uid = st.session_state["user_id"]
    sidebar_client = _client(timeout_seconds=5.0)
    threads, _ = _safe(sidebar_client.list_threads, uid)
    connectors, _ = _safe(sidebar_client.list_connectors, uid)

    with st.sidebar:
        # Gemini header: ✦ ORBIT + search toggle
        h_left, h_right = st.columns([4, 1])
        h_left.markdown("### ✦ ORBIT")
        if h_right.button("🔍", key="toggle_search_btn", help="Search conversations"):
            st.session_state["show_chat_search"] = not st.session_state["show_chat_search"]
            if not st.session_state["show_chat_search"]:
                st.session_state["chat_search_query"] = ""

        if st.session_state["show_chat_search"]:
            st.session_state["chat_search_query"] = st.text_input(
                "Search chats",
                value=st.session_state["chat_search_query"],
                placeholder="Filter chats...",
                label_visibility="collapsed",
                key="sidebar_search_input",
            )

        # Primary Gemini navigation rail
        if st.button("📝  New chat", key="nav_new_chat", width="stretch"):
            st.session_state["active_session_id"] = f"chat_{uuid4().hex[:8]}"
            st.session_state["messages"] = []
            st.session_state["pending_approval"] = None
            st.rerun()

        if st.button("▦  Library", key="nav_library", width="stretch"):
            _open_library_dialog(client, uid)

        if st.button("🕒  Scheduled", key="nav_scheduled", width="stretch"):
            _open_tasks_dialog(sidebar_client, uid)

        if st.button("🧠  Memory", key="nav_memory", width="stretch"):
            _open_memory_dialog(sidebar_client, uid)

        if st.button("🔌  Connectors", key="nav_connectors", width="stretch"):
            _open_connectors_dialog(sidebar_client, uid)

        with st.popover("⋯  More", width="stretch"):
            if st.button("📊  Profile & Usage", key="more_usage", width="stretch"):
                _open_usage_profile_dialog(sidebar_client, uid)
            if st.button("🧩  MCP Servers & Tools", key="more_mcp", width="stretch"):
                _open_mcp_dialog(sidebar_client)
            if st.button("🗑️  Clear current chat", key="more_clear", width="stretch"):
                st.session_state["messages"] = []
                st.session_state["pending_approval"] = None
                st.rerun()

        st.markdown("<div class='orbit-section-label'>Notebooks</div>", unsafe_allow_html=True)
        if st.button("＋  New notebook", key="nav_new_notebook", width="stretch"):
            st.session_state["active_session_id"] = f"nb_{uuid4().hex[:8]}"
            st.session_state["messages"] = []
            st.session_state["pending_approval"] = None
            _open_library_dialog(client, uid)

        st.markdown("<div class='orbit-section-label'>All</div>", unsafe_allow_html=True)
        query_filter = st.session_state.get("chat_search_query", "").strip().lower()
        filtered_threads = [
            t
            for t in (threads or [])
            if not query_filter
            or query_filter in str(t.get("title") or t.get("session_id", "")).lower()
        ]

        if filtered_threads:
            for thread in filtered_threads[:20]:
                sid = thread["session_id"]
                raw_title = (thread.get("title") or sid).strip()
                title = raw_title[:26] + ("…" if len(raw_title) > 26 else "")
                is_current = sid == st.session_state["active_session_id"]
                c1, c2 = st.columns([5, 1])
                if c1.button(
                    f"{'▸ ' if is_current else ''}{title}",
                    key=f"chat_hist_{sid}",
                    width="stretch",
                ):
                    st.session_state["active_session_id"] = sid
                    st.session_state["pending_approval"] = None
                    _safe(client.switch_thread, uid, sid)
                    hist, _ = _safe(client.get_thread_messages, uid, sid)
                    if hist and isinstance(hist.get("messages"), list):
                        st.session_state["messages"] = [
                            {
                                "role": "assistant"
                                if m.get("role") == "ai"
                                else "user",
                                "content": m.get("content", ""),
                                "sources": [],
                            }
                            for m in hist["messages"]
                            if m.get("role") in {"human", "user", "ai", "assistant"}
                            and str(m.get("content", "")).strip()
                        ]
                    st.rerun()
                if c2.button("✕", key=f"del_chat_{sid}"):
                    _safe(client.delete_thread, uid, sid)
                    if is_current:
                        st.session_state["active_session_id"] = f"chat_{uuid4().hex[:8]}"
                        st.session_state["messages"] = []
                    st.rerun()
        else:
            st.caption("Your conversations will appear here.")

        st.divider()
        p_col1, p_col2 = st.columns([4.5, 1])
        p_col1.markdown("**ORBIT Workspace**")
        p_col1.caption(f"Account · `{uid}`")
        if p_col2.button("⚙", key="footer_settings_btn", help="Profile, usage & quotas"):
            _open_usage_profile_dialog(sidebar_client, uid)

    return list(connectors or [])


def _submit_message(client: OrbitAPIClient, prompt_text: str, attachments: list[str] | None = None) -> None:
    uid = st.session_state["user_id"]
    sid = st.session_state["active_session_id"]

    display_text = prompt_text.strip()
    if attachments and display_text:
        user_bubble = f"{display_text}\n\n*Attached: {', '.join(attachments)}*"
        backend_prompt = f"{display_text}\n\n[User attached document(s): {', '.join(attachments)}]"
    elif attachments and not display_text:
        st.session_state["messages"].append(
            {"role": "user", "content": f"Uploaded: {', '.join(attachments)}", "sources": []}
        )
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": f"I've indexed **{', '.join(attachments)}**. Ask me anything about what's inside!",
                "sources": [],
            }
        )
        return
    else:
        user_bubble = display_text
        backend_prompt = display_text

    st.session_state["messages"].append(
        {"role": "user", "content": user_bubble, "sources": []}
    )
    with st.chat_message("user"):
        st.markdown(user_bubble)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            resp, err = _safe(
                client.run_workflow,
                user_id=uid,
                session_id=sid,
                message=backend_prompt,
                reasoning_effort=st.session_state.get("reasoning_effort", "auto"),
            )
        if err:
            friendly = "I couldn't reach the assistant service right now. Please try again in a moment."
            st.error(friendly)
            st.session_state["messages"].append(
                {"role": "assistant", "content": friendly, "sources": []}
            )
            return

        answer = (resp or {}).get("final_response", "").strip()
        sources = (resp or {}).get("sources", []) or []
        status = (resp or {}).get("status", "completed")

        if status == "awaiting_approval":
            st.session_state["pending_approval"] = (resp or {}).get("pending_approval") or {}
            answer = answer or "Please review and confirm this action before I proceed."
        else:
            st.session_state["pending_approval"] = None

        answer = answer or "I finished processing your request, though no response text was produced. Please try rephrasing or switching Thinking effort."
        st.markdown(answer)
        if sources:
            with st.expander("Sources", expanded=False):
                for s in sources:
                    st.markdown(f"- {s}")

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="ORBIT",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    is_empty = not st.session_state["messages"]
    _inject_gemini_theme(is_empty=is_empty)

    client = _client()
    connectors = _render_sidebar(client)

    uid = st.session_state["user_id"]
    sid = st.session_state["active_session_id"]

    # Top Gemini utility bar: Thinking effort pill on left + Connectors status pill on right
    effort_labels = {
        "auto": "✦ Auto — Smart routing",
        "low": "⚡ Fast — Low effort",
        "medium": "⚖️ Balanced — Medium effort",
        "high": "🧠 Deep — High effort",
    }
    top_left, _, top_right = st.columns([2.3, 3.6, 1.4])
    top_left.selectbox(
        "Thinking effort",
        options=["auto", "low", "medium", "high"],
        format_func=lambda k: effort_labels.get(k, k),
        key="reasoning_effort",
        label_visibility="collapsed",
        help="Auto uses lighter, lower-cost models for quick requests and stronger models for deep analysis.",
    )
    active_conn_count = sum(1 for c in connectors if c.get("enabled") and c.get("configured"))
    conn_pill_label = f"🔌 {active_conn_count} Active" if active_conn_count else "🔌 Apps"
    if top_right.button(conn_pill_label, key="top_connectors_pill", width="stretch"):
        _open_connectors_dialog(_client(timeout_seconds=5.0), uid)

    # Centered Gemini-style Homescreen when conversation is empty
    if is_empty:
        st.markdown(
            """
            <div class="orbit-hero-wrap">
                <div class="orbit-emblem">✦</div>
                <div class="orbit-hero-title">Hi there, let's get into it</div>
                <div class="orbit-hero-sub">
                    Drop PDFs, search the web, manage tasks, draft articles, or use connected apps (Gmail, Calendar, Drive, GitHub, Notion) — everything routes automatically.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pill_cols = st.columns(5)
        starters = [
            ("💬 Chat", "What can you help me automate across my documents, web research, and tasks?"),
            ("🔎 Research", "Research top open-source vector databases and compare them"),
            ("📄 Docs", "Summarize the key points from my uploaded documents"),
            ("✅ Task", "Create a task to follow up tomorrow and draft an email"),
            ("✍️ Write", "Write a clear technical overview of Hybrid RAG architecture"),
        ]
        for idx, (label, prompt_val) in enumerate(starters):
            if pill_cols[idx].button(label, key=f"starter_pill_{idx}", width="stretch"):
                _submit_message(client, prompt_val)

    # Render conversation turns
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources", expanded=False):
                    for s in msg["sources"]:
                        st.markdown(f"- {s}")

    # Inline confirmation prompt if waiting for human approval
    pending = st.session_state.get("pending_approval")
    if pending:
        with st.container(border=True):
            st.markdown("**Confirmation required**")
            reason = pending.get("reason") or "Please confirm before proceeding with this external action."
            st.write(reason)
            if pending.get("drafts"):
                for d in pending["drafts"]:
                    st.caption(f"To: {d.get('recipient', '')} | Subject: {d.get('subject', '')}")
            b1, b2 = st.columns(2)
            if b1.button("Approve", type="primary", width="stretch"):
                resumed, err = _safe(
                    client.resume_workflow,
                    user_id=uid,
                    session_id=sid,
                    approved=True,
                    note="Approved by user",
                )
                st.session_state["pending_approval"] = None
                if err:
                    st.error(err)
                elif resumed:
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": resumed.get("final_response", "Approved and completed."),
                            "sources": resumed.get("sources", []),
                        }
                    )
                st.rerun()
            if b2.button("Cancel", width="stretch"):
                resumed, err = _safe(
                    client.resume_workflow,
                    user_id=uid,
                    session_id=sid,
                    approved=False,
                    note="Cancelled by user",
                )
                st.session_state["pending_approval"] = None
                if err:
                    st.error(err)
                elif resumed:
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": resumed.get("final_response", "Action cancelled."),
                            "sources": [],
                        }
                    )
                st.rerun()

    # Unified Gemini-style pill prompt composer with native drag-and-drop file attachment
    submission = st.chat_input(
        "Ask ORBIT, drop PDFs, or mention Gmail, Calendar, Drive, GitHub, Notion...",
        accept_file="multiple",
        file_type=["pdf", "txt", "md"],
    )
    if submission is not None:
        if isinstance(submission, str):
            prompt_text = submission
            attached_files: list[Any] = []
        else:
            prompt_text = getattr(submission, "text", "") or ""
            attached_files = list(getattr(submission, "files", []) or [])

        uploaded_names = _auto_ingest_files(client, uid, attached_files) if attached_files else []
        if prompt_text.strip() or uploaded_names:
            _submit_message(client, prompt_text, uploaded_names)


if __name__ == "__main__":
    main()
