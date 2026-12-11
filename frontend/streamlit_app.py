"""ORBIT AI — Unified Dynamic Chat Interface.

Runs purely as a thin presentation layer talking to FastAPI via OrbitAPIClient.
All routing (RAG over uploaded documents, web research, article writing, task/email
automation, and memory recall) happens dynamically behind the scenes—just like ChatGPT.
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


def _render_sidebar(client: OrbitAPIClient) -> None:
    uid = st.session_state["user_id"]
    sidebar_client = _client(timeout_seconds=5.0)
    threads, threads_err = _safe(sidebar_client.list_threads, uid)
    backend_reachable = threads_err is None

    with st.sidebar:
        st.markdown("## ORBIT")

        if st.button("＋ New chat", use_container_width=True, type="primary"):
            st.session_state["active_session_id"] = f"chat_{uuid4().hex[:8]}"
            st.session_state["messages"] = []
            st.session_state["pending_approval"] = None
            st.rerun()

        # Subtle compact drawers so files, tasks, and memories stay accessible without manual workspace switching
        p_files, p_tasks, p_mem = st.columns(3)

        with p_files.popover("Files", use_container_width=True):
            st.markdown("#### Your Documents")
            st.caption("Upload PDF, TXT, or Markdown files — ORBIT indexes and queries them automatically.")
            sidebar_uploads = st.file_uploader(
                "Upload files",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="sidebar_auto_uploader",
            )
            if sidebar_uploads and backend_reachable:
                newly = _auto_ingest_files(client, uid, list(sidebar_uploads))
                if newly:
                    st.success(f"Ready: {', '.join(newly)}")

            docs, _ = (
                _safe(sidebar_client.list_documents, uid)
                if backend_reachable
                else (None, None)
            )
            if docs:
                for doc in docs:
                    dc1, dc2 = st.columns([4, 1])
                    dc1.write(f"📄 {doc['filename']}")
                    if dc2.button("✕", key=f"rm_doc_{doc['doc_id']}"):
                        _safe(client.delete_document, uid, doc["doc_id"])
                        st.rerun()
            else:
                st.caption("No uploaded documents yet.")

        with p_tasks.popover("Tasks", use_container_width=True):
            st.markdown("#### Tasks & Drafts")
            action_state, _ = (
                _safe(sidebar_client.get_action_state, uid)
                if backend_reachable
                else (None, None)
            )
            tasks = (action_state or {}).get("tasks", [])
            drafts = (action_state or {}).get("email_drafts", [])
            if tasks:
                for t in tasks:
                    tc1, tc2 = st.columns([4, 2])
                    done_mark = "✓ " if t["status"] == "completed" else ""
                    tc1.write(f"{done_mark}{t['title']}")
                    if t["status"] != "completed" and tc2.button("Done", key=f"done_{t['task_id']}"):
                        _safe(
                            client.update_task_status,
                            user_id=uid,
                            task_id=t["task_id"],
                            status="completed",
                        )
                        st.rerun()
            else:
                st.caption("No tasks yet. Ask ORBIT in chat to create reminders.")

            if drafts:
                st.divider()
                st.markdown("**Recent Drafts**")
                for d in drafts[:5]:
                    st.caption(f"To: {d['recipient']} — {d['subject']} ({d['status']})")

        with p_mem.popover("Memory", use_container_width=True):
            st.markdown("#### Remembered Context")
            st.caption("Automatically learned from your conversations.")
            memories, _ = (
                _safe(sidebar_client.list_memories, uid)
                if backend_reachable
                else (None, None)
            )
            if memories:
                for mem in memories[:15]:
                    mc1, mc2 = st.columns([4, 1])
                    mc1.write(f"• {mem['content']}")
                    if mc2.button("✕", key=f"rm_mem_{mem['memory_id']}"):
                        _safe(client.delete_memory, uid, mem["memory_id"])
                        st.rerun()
            else:
                st.caption("Nothing saved yet.")

        st.divider()
        st.caption("Recent chats")
        if threads:
            for thread in threads[:20]:
                sid = thread["session_id"]
                raw_title = (thread.get("title") or sid).strip()
                title = raw_title[:28] + ("…" if len(raw_title) > 28 else "")
                is_current = sid == st.session_state["active_session_id"]
                c1, c2 = st.columns([5, 1])
                if c1.button(
                    f"{'▸ ' if is_current else ''}{title}",
                    key=f"chat_hist_{sid}",
                    use_container_width=True,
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
        if st.button("🔌 Connectors", use_container_width=True):
            _open_connectors_dialog(sidebar_client, uid)
        if st.button("👤 Profile & Usage", use_container_width=True):
            _open_usage_profile_dialog(sidebar_client, uid)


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
                if b1.button("Connect & Verify", key=f"conn_save_{cid}", type="primary", use_container_width=True):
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

                if configured and b2.button("Test", key=f"conn_test_{cid}", use_container_width=True):
                    tres, terr = _safe(client.test_connector, cid, user_id=uid)
                    if terr:
                        st.error(terr)
                    elif tres and tres.get("ok"):
                        st.success(f"Verified: {tres.get('account_label') or conn['name']}")
                    elif tres:
                        st.error(tres.get("message", "Test failed."))

                if configured and b3.button("Disconnect", key=f"conn_del_{cid}", use_container_width=True):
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
    if h2.button("Refresh", use_container_width=True):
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
            use_container_width=True,
            hide_index=True,
        )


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
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _init_state()
    client = _client()
    _render_sidebar(client)

    uid = st.session_state["user_id"]
    sid = st.session_state["active_session_id"]

    effort_labels = {
        "auto": "✦ Auto — Smart routing",
        "low": "⚡ Fast — Low effort",
        "medium": "⚖️ Balanced — Medium effort",
        "high": "🧠 Deep — High effort",
    }
    top_col, _ = st.columns([2, 3])
    top_col.selectbox(
        "Thinking effort",
        options=["auto", "low", "medium", "high"],
        format_func=lambda k: effort_labels.get(k, k),
        key="reasoning_effort",
        label_visibility="collapsed",
        help="Auto uses lighter, lower-cost models for quick requests and stronger models for deep analysis.",
    )

    # Welcome hero when conversation is empty
    if not st.session_state["messages"]:
        st.markdown("### Where should we start?")
        st.caption(
            "Ask a question, drop PDF/TXT/MD files in the message bar below, research topics, draft articles, or plan tasks—everything routes automatically."
        )
        chip_cols = st.columns(3)
        suggestions = [
            "Research top open-source vector databases and compare them",
            "Create a task to follow up tomorrow and draft an email",
            "Write a clear technical overview of Hybrid RAG architecture",
        ]
        for idx, suggestion in enumerate(suggestions):
            if chip_cols[idx].button(suggestion, key=f"suggest_{idx}", use_container_width=True):
                _submit_message(client, suggestion)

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
            if b1.button("Approve", type="primary", use_container_width=True):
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
            if b2.button("Cancel", use_container_width=True):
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

    # Unified ChatGPT-style prompt composer with native drag-and-drop file attachment
    submission = st.chat_input(
        "Message ORBIT or attach documents (PDF, TXT, MD)...",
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
