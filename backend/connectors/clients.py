"""Real HTTP / IMAP / SMTP clients for Gmail, Google Calendar, Google Drive, GitHub, and Notion."""

from __future__ import annotations

import base64
import email
import imaplib
import smtplib
from email.header import decode_header
from email.message import EmailMessage
from io import BytesIO
from typing import Any
from urllib.parse import quote

import httpx

_DEFAULT_TIMEOUT = 15.0


def _decode_mime_header(raw: str | None) -> str:
    if not raw:
        return ""
    parts: list[str] = []
    for chunk, enc in decode_header(raw):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(enc or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts).strip()


def _extract_email_body(msg: email.message.Message, max_chars: int = 2200) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "").lower()
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()[:max_chars]
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()[:max_chars]
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace").strip()[:max_chars]
    return ""


class GitHubConnectorClient:
    """GitHub REST API v3 client."""

    BASE_URL = "https://api.github.com"

    def __init__(
        self,
        token: str | None = None,
        *,
        default_repo: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._token = (token or "").strip()
        self._default_repo = (default_repo or "").strip()
        self._client = http_client

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "ORBIT-AI-Connector/1.0",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            resp = client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()

    def test_connection(self) -> dict[str, Any]:
        if not self._token:
            raise ValueError("GitHub Personal Access Token is required to verify your account.")
        data = self._request("GET", "/user")
        return {
            "ok": True,
            "account_label": f"@{data.get('login', 'github_user')}",
            "name": data.get("name"),
        }

    def search_repos(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        data = self._request(
            "GET",
            "/search/repositories",
            params={"q": query.strip(), "per_page": max(1, min(int(limit), 10))},
        )
        return [
            {
                "full_name": item.get("full_name"),
                "description": (item.get("description") or "")[:240],
                "stars": item.get("stargazers_count", 0),
                "language": item.get("language"),
                "url": item.get("html_url"),
            }
            for item in (data.get("items") or [])
        ]

    def list_issues(
        self, repo: str | None = None, *, state: str = "open", limit: int = 5
    ) -> list[dict[str, Any]]:
        target_repo = (repo or self._default_repo).strip()
        if not target_repo or "/" not in target_repo:
            raise ValueError("Repository must be in 'owner/repo' format (or configure Default Repo).")
        data = self._request(
            "GET",
            f"/repos/{target_repo}/issues",
            params={"state": state, "per_page": max(1, min(int(limit), 15))},
        )
        return [
            {
                "number": item.get("number"),
                "title": item.get("title"),
                "state": item.get("state"),
                "author": (item.get("user") or {}).get("login"),
                "url": item.get("html_url"),
                "body": (item.get("body") or "")[:300],
            }
            for item in (data if isinstance(data, list) else [])
            if "pull_request" not in item
        ]

    def read_file(
        self, path: str, *, repo: str | None = None, ref: str | None = None, max_chars: int = 3000
    ) -> dict[str, Any]:
        target_repo = (repo or self._default_repo).strip()
        if not target_repo or "/" not in target_repo:
            raise ValueError("Repository must be in 'owner/repo' format.")
        params = {"ref": ref} if ref else None
        data = self._request(
            "GET",
            f"/repos/{target_repo}/contents/{path.lstrip('/')}",
            params=params,
        )
        if isinstance(data, list):
            return {
                "repo": target_repo,
                "path": path,
                "type": "dir",
                "entries": [e.get("name") for e in data[:30]],
            }
        raw_b64 = str(data.get("content", "")).replace("\n", "")
        decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace") if raw_b64 else ""
        return {
            "repo": target_repo,
            "path": data.get("path", path),
            "url": data.get("html_url"),
            "content": decoded[:max_chars],
        }

    def create_issue(
        self,
        *,
        title: str,
        body: str = "",
        repo: str | None = None,
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        if not self._token:
            raise ValueError("GitHub token is required to create issues.")
        target_repo = (repo or self._default_repo).strip()
        if not target_repo or "/" not in target_repo:
            raise ValueError("Repository must be in 'owner/repo' format.")
        payload: dict[str, Any] = {"title": title.strip(), "body": body}
        if labels:
            payload["labels"] = labels
        data = self._request("POST", f"/repos/{target_repo}/issues", json=payload)
        return {
            "number": data.get("number"),
            "title": data.get("title"),
            "url": data.get("html_url"),
            "state": data.get("state"),
        }


class NotionConnectorClient:
    """Notion REST API v1 client."""

    BASE_URL = "https://api.notion.com/v1"

    def __init__(
        self,
        api_key: str,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        if not self._api_key:
            raise ValueError("Notion Integration Token is required.")
        self._client = http_client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            resp = client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()

    @staticmethod
    def _extract_title(page_obj: dict[str, Any]) -> str:
        props = page_obj.get("properties") or {}
        for prop in props.values():
            if isinstance(prop, dict) and prop.get("type") == "title":
                return "".join(
                    t.get("plain_text", "") for t in (prop.get("title") or [])
                ).strip() or "Untitled"
        return "Untitled"

    @staticmethod
    def _extract_block_text(block: dict[str, Any]) -> str:
        btype = block.get("type", "")
        inner = block.get(btype) or {}
        rich = inner.get("rich_text") or []
        return "".join(t.get("plain_text", "") for t in rich).strip()

    def test_connection(self) -> dict[str, Any]:
        data = self._request("GET", "/users/me")
        return {
            "ok": True,
            "account_label": data.get("name") or data.get("id", "Notion Integration"),
        }

    def search_pages(self, query: str = "", limit: int = 5) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "page_size": max(1, min(int(limit), 10)),
            "filter": {"property": "object", "value": "page"},
        }
        if query.strip():
            payload["query"] = query.strip()
        data = self._request("POST", "/search", json=payload)
        return [
            {
                "page_id": p.get("id"),
                "title": self._extract_title(p),
                "url": p.get("url"),
                "last_edited_time": p.get("last_edited_time"),
            }
            for p in (data.get("results") or [])
        ]

    def read_page(self, page_id: str, max_chars: int = 2800) -> dict[str, Any]:
        pid = page_id.strip()
        page = self._request("GET", f"/pages/{pid}")
        blocks = self._request("GET", f"/blocks/{pid}/children", params={"page_size": 50})
        lines = [
            self._extract_block_text(b)
            for b in (blocks.get("results") or [])
            if isinstance(b, dict)
        ]
        body = "\n".join(line for line in lines if line)[:max_chars]
        return {
            "page_id": pid,
            "title": self._extract_title(page),
            "url": page.get("url"),
            "content": body,
        }

    def create_page(
        self, *, parent_page_id: str, title: str, content: str = ""
    ) -> dict[str, Any]:
        children = []
        for para in [p.strip() for p in content.split("\n\n") if p.strip()][:10]:
            children.append(
                {
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [{"type": "text", "text": {"content": para[:1900]}}]
                    },
                }
            )
        payload = {
            "parent": {"page_id": parent_page_id.strip()},
            "properties": {
                "title": [{"type": "text", "text": {"content": title.strip()[:200]}}]
            },
            "children": children,
        }
        data = self._request("POST", "/pages", json=payload)
        return {
            "page_id": data.get("id"),
            "title": title.strip(),
            "url": data.get("url"),
        }


class GoogleCalendarConnectorClient:
    """Google Calendar REST API v3 client using OAuth access token."""

    BASE_URL = "https://www.googleapis.com/calendar/v3"

    def __init__(
        self,
        access_token: str,
        *,
        calendar_id: str = "primary",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._token = access_token.strip()
        if not self._token:
            raise ValueError("Google OAuth access token is required for Google Calendar.")
        self._calendar_id = (calendar_id or "primary").strip()
        self._client = http_client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            resp = client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp.json()

    def test_connection(self) -> dict[str, Any]:
        data = self._request("GET", "/users/me/calendarList", params={"maxResults": 1})
        items = data.get("items") or []
        label = items[0].get("summary", "primary") if items else "Google Calendar"
        return {"ok": True, "account_label": label}

    def list_events(
        self, *, query: str | None = None, time_min: str | None = None, max_results: int = 8
    ) -> list[dict[str, Any]]:
        cal = quote(self._calendar_id, safe="")
        params: dict[str, Any] = {
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": max(1, min(int(max_results), 20)),
        }
        if query and query.strip():
            params["q"] = query.strip()
        if time_min and time_min.strip():
            params["timeMin"] = time_min.strip()
        data = self._request("GET", f"/calendars/{cal}/events", params=params)
        return [
            {
                "event_id": ev.get("id"),
                "summary": ev.get("summary", "(No title)"),
                "start": (ev.get("start") or {}).get("dateTime")
                or (ev.get("start") or {}).get("date"),
                "end": (ev.get("end") or {}).get("dateTime")
                or (ev.get("end") or {}).get("date"),
                "location": ev.get("location"),
                "url": ev.get("htmlLink"),
            }
            for ev in (data.get("items") or [])
        ]

    def create_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        attendees: list[str] | None = None,
    ) -> dict[str, Any]:
        cal = quote(self._calendar_id, safe="")
        body: dict[str, Any] = {
            "summary": summary.strip(),
            "description": description,
            "start": {"dateTime": start_iso.strip()},
            "end": {"dateTime": end_iso.strip()},
        }
        if attendees:
            body["attendees"] = [{"email": addr.strip()} for addr in attendees if addr.strip()]
        ev = self._request("POST", f"/calendars/{cal}/events", json=body)
        return {
            "event_id": ev.get("id"),
            "summary": ev.get("summary"),
            "url": ev.get("htmlLink"),
        }


class GoogleDriveConnectorClient:
    """Google Drive REST API v3 client using OAuth access token."""

    BASE_URL = "https://www.googleapis.com/drive/v3"

    def __init__(
        self,
        access_token: str,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._token = access_token.strip()
        if not self._token:
            raise ValueError("Google OAuth access token is required for Google Drive.")
        self._client = http_client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def _request_raw(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self.BASE_URL}{path}"
        if self._client is not None:
            resp = self._client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            resp = client.request(method, url, headers=self._headers(), **kwargs)
            resp.raise_for_status()
            return resp

    def test_connection(self) -> dict[str, Any]:
        data = self._request_raw("GET", "/about", params={"fields": "user"}).json()
        user = data.get("user") or {}
        label = user.get("emailAddress") or user.get("displayName") or "Google Drive"
        return {"ok": True, "account_label": label}

    def search_files(self, query: str = "", page_size: int = 8) -> list[dict[str, Any]]:
        escaped = query.strip().replace("'", "\\'")
        q_filter = (
            f"trashed = false and name contains '{escaped}'"
            if escaped
            else "trashed = false"
        )
        data = self._request_raw(
            "GET",
            "/files",
            params={
                "q": q_filter,
                "pageSize": max(1, min(int(page_size), 20)),
                "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
            },
        ).json()
        return list(data.get("files") or [])

    def read_file(self, file_id: str, max_chars: int = 2800) -> dict[str, Any]:
        fid = quote(file_id.strip(), safe="")
        meta = self._request_raw(
            "GET",
            f"/files/{fid}",
            params={"fields": "id,name,mimeType,webViewLink"},
        ).json()
        mime = str(meta.get("mimeType", ""))
        if mime == "application/vnd.google-apps.document":
            content_resp = self._request_raw(
                "GET", f"/files/{fid}/export", params={"mimeType": "text/plain"}
            )
            text = content_resp.text
        elif mime == "application/vnd.google-apps.spreadsheet":
            content_resp = self._request_raw(
                "GET", f"/files/{fid}/export", params={"mimeType": "text/csv"}
            )
            text = content_resp.text
        else:
            content_resp = self._request_raw(
                "GET", f"/files/{fid}", params={"alt": "media"}
            )
            if mime == "application/pdf":
                from pypdf import PdfReader

                reader = PdfReader(BytesIO(content_resp.content))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                text = content_resp.text
        return {
            "file_id": meta.get("id", file_id),
            "name": meta.get("name"),
            "mime_type": mime,
            "url": meta.get("webViewLink"),
            "content": text[:max_chars],
        }


class GmailConnectorClient:
    """Real Gmail client supporting App Password (IMAP/SMTP) OR OAuth access token (Gmail REST API)."""

    REST_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"

    def __init__(
        self,
        *,
        email_address: str = "",
        app_password: str = "",
        access_token: str = "",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._email = email_address.strip()
        self._app_password = app_password.strip()
        self._access_token = access_token.strip()
        self._client = http_client
        if not self._access_token and not (self._email and self._app_password):
            raise ValueError(
                "Provide either Gmail address + App Password OR a Google OAuth access token."
            )

    def _rest_request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {self._access_token}"}
        url = f"{self.REST_BASE}{path}"
        if self._client is not None:
            resp = self._client.request(method, url, headers=headers, **kwargs)
            resp.raise_for_status()
            return resp.json()
        with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
            resp = client.request(method, url, headers=headers, **kwargs)
            resp.raise_for_status()
            return resp.json()

    def test_connection(self) -> dict[str, Any]:
        if self._access_token:
            prof = self._rest_request("GET", "/profile")
            return {"ok": True, "account_label": prof.get("emailAddress", "Gmail OAuth")}
        with imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=_DEFAULT_TIMEOUT) as imap:
            imap.login(self._email, self._app_password)
            imap.logout()
        return {"ok": True, "account_label": self._email}

    def search_messages(self, query: str = "", limit: int = 5) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 15))
        if self._access_token:
            data = self._rest_request(
                "GET", "/messages", params={"q": query.strip(), "maxResults": cap}
            )
            results: list[dict[str, Any]] = []
            for m in data.get("messages") or []:
                detail = self._rest_request(
                    "GET",
                    f"/messages/{m['id']}",
                    params={"format": "metadata", "metadataHeaders": ["Subject", "From", "Date"]},
                )
                hdrs = {
                    h["name"]: h["value"]
                    for h in ((detail.get("payload") or {}).get("headers") or [])
                }
                results.append(
                    {
                        "message_id": m["id"],
                        "subject": hdrs.get("Subject", "(No subject)"),
                        "from": hdrs.get("From", ""),
                        "date": hdrs.get("Date", ""),
                        "snippet": (detail.get("snippet") or "")[:240],
                    }
                )
            return results

        with imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=_DEFAULT_TIMEOUT) as imap:
            imap.login(self._email, self._app_password)
            imap.select("INBOX", readonly=True)
            criteria = f'(TEXT "{query.strip()}")' if query.strip() else "ALL"
            _, msg_nums = imap.search(None, criteria)
            ids = (msg_nums[0] or b"").split()[-cap:]
            items: list[dict[str, Any]] = []
            for num in reversed(ids):
                _, fetched = imap.fetch(num, "(BODY.PEEK[HEADER.FIELDS (SUBJECT FROM DATE)])")
                raw_hdr = fetched[0][1] if fetched and isinstance(fetched[0], tuple) else b""
                parsed = email.message_from_bytes(raw_hdr)
                items.append(
                    {
                        "message_id": num.decode("ascii", errors="ignore"),
                        "subject": _decode_mime_header(parsed.get("Subject")) or "(No subject)",
                        "from": _decode_mime_header(parsed.get("From")),
                        "date": str(parsed.get("Date") or ""),
                    }
                )
            return items

    def read_message(self, message_id: str, max_chars: int = 2200) -> dict[str, Any]:
        mid = message_id.strip()
        if self._access_token:
            detail = self._rest_request("GET", f"/messages/{mid}", params={"format": "raw"})
            raw_bytes = base64.urlsafe_b64decode(detail["raw"].encode("ascii"))
            parsed = email.message_from_bytes(raw_bytes)
            return {
                "message_id": mid,
                "subject": _decode_mime_header(parsed.get("Subject")),
                "from": _decode_mime_header(parsed.get("From")),
                "date": str(parsed.get("Date") or ""),
                "body": _extract_email_body(parsed, max_chars=max_chars),
            }

        with imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=_DEFAULT_TIMEOUT) as imap:
            imap.login(self._email, self._app_password)
            imap.select("INBOX", readonly=True)
            _, fetched = imap.fetch(mid.encode("ascii"), "(RFC822)")
            raw_bytes = fetched[0][1] if fetched and isinstance(fetched[0], tuple) else b""
            parsed = email.message_from_bytes(raw_bytes)
            return {
                "message_id": mid,
                "subject": _decode_mime_header(parsed.get("Subject")),
                "from": _decode_mime_header(parsed.get("From")),
                "date": str(parsed.get("Date") or ""),
                "body": _extract_email_body(parsed, max_chars=max_chars),
            }

    def send_message(self, *, to: str, subject: str, body: str) -> dict[str, Any]:
        msg = EmailMessage()
        if self._email:
            msg["From"] = self._email
        msg["To"] = to.strip()
        msg["Subject"] = subject.strip()
        msg.set_content(body)

        if self._access_token:
            raw_encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
            sent = self._rest_request("POST", "/messages/send", json={"raw": raw_encoded})
            return {"ok": True, "message_id": sent.get("id"), "to": to.strip(), "subject": subject.strip()}

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=_DEFAULT_TIMEOUT) as smtp:
            smtp.login(self._email, self._app_password)
            smtp.send_message(msg)
        return {"ok": True, "to": to.strip(), "subject": subject.strip(), "transport": "smtp_ssl"}
