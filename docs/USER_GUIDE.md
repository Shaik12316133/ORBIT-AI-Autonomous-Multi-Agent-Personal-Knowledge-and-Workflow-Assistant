# ORBIT AI — User Guide

## Starting ORBIT
1. Ensure PostgreSQL is running and `.env` is configured (`GROQ_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL`).
2. Start the FastAPI backend:
   ```powershell
   python -m uvicorn backend.main:app --reload
   ```
3. Launch the unified ChatGPT-style interface:
   ```powershell
   streamlit run frontend/streamlit_app.py
   ```

---

## Using ORBIT Dynamically
- **One Unified Chat**: Just ask naturally in the message bar—ORBIT automatically detects your intent and routes behind the scenes between conversational chat, document RAG, web research, article writing & revision, task planning, and memory recall.
- **Drag-and-Drop Document Intelligence**: Attach `.pdf`, `.txt`, or `.md` files right inside the message bar (or via **Files** in the sidebar). ORBIT indexes uploaded documents automatically in the background—no manual chunk size, overlap, or search mode configuration required.
- **Inline Confirmations**: Whenever you ask ORBIT to draft an email or schedule an external action, it prepares the draft safely and asks for one-click **Approve** or **Cancel** confirmation right inside the chat.
- **Sidebar History & Minimal Drawers**: Start a **＋ New chat**, revisit **Recent chats**, or inspect saved **Files**, **Tasks**, and **Memory** without switching workspaces.
