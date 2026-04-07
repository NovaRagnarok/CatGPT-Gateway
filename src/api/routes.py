"""
API routes — FastAPI router for ChatGPT interaction.

Endpoints:
  POST /chat              Send a message in the current/new thread
  POST /thread/{id}/chat  Send a message in a specific thread
  POST /thread/new        Start a new conversation
  GET  /threads           List recent threads
  GET  /status            Health check + login status
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    AttachmentRequest,
    ChatRequest,
    ChatResponse,
    ImageInfoResponse,
    StatusResponse,
    ThreadInfo,
    ThreadListResponse,
)
from src.api.openai_routes import _download_file
from src.browser.manager import BrowserManager
from src.chatgpt.client import ChatGPTClient
from src.log import setup_logging

log = setup_logging("api_routes")

router = APIRouter()

# Serialize browser access — single page, not thread-safe.
# Resolve the lock lazily per running event loop so it is not bound to an
# import-time loop that differs from the ASGI request loop.
_lock: asyncio.Lock | None = None
_lock_loop: asyncio.AbstractEventLoop | None = None

# Global reference — set by the server on startup
_client: ChatGPTClient | None = None
_browser: BrowserManager | None = None


def set_client(client: ChatGPTClient, browser: BrowserManager) -> None:
    """Called by server.py to inject the ChatGPT client instance."""
    global _client, _browser
    _client = client
    _browser = browser


def _get_client():
    if _client is None:
        raise HTTPException(status_code=503, detail="ChatGPT client not initialized")
    return _client


def _request_lock() -> asyncio.Lock:
    global _lock, _lock_loop
    loop = asyncio.get_running_loop()
    if _lock is None or _lock_loop is not loop:
        _lock = asyncio.Lock()
        _lock_loop = loop
    return _lock


def _build_response(result) -> ChatResponse:
    """Convert internal ChatResponse to API ChatResponse with image data."""
    images = [
        ImageInfoResponse(
            url=img.url,
            alt=img.alt,
            local_path=img.local_path,
            prompt_title=img.prompt_title,
        )
        for img in (result.images or [])
    ]
    return ChatResponse(
        message=result.message,
        thread_id=result.thread_id,
        response_time_ms=result.response_time_ms,
        images=images,
        has_images=result.has_images,
    )


def _attachment_is_image(attachment: AttachmentRequest) -> bool:
    content_type = str(attachment.content_type or "").strip().lower()
    if content_type.startswith("image/"):
        return True

    name = f"{attachment.filename} {attachment.url}".lower()
    return any(ext in name for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))


async def _resolve_attachments(req: ChatRequest) -> tuple[list[str], list[str]]:
    image_paths: list[str] = []
    file_paths: list[str] = []

    for attachment in req.attachments:
        local_path = await _download_file(attachment.url)
        if not local_path:
            continue
        if _attachment_is_image(attachment):
            image_paths.append(local_path)
        else:
            file_paths.append(local_path)

    if image_paths or file_paths:
        log.info(
            f"Resolved {len(image_paths)} image(s) and {len(file_paths)} file(s) from request attachments"
        )
    return image_paths, file_paths


# ── Chat ────────────────────────────────────────────────────────


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Send a message in the current conversation."""
    client = _get_client()
    log.info(f"POST /chat — {len(req.message)} chars, {len(req.attachments)} attachment(s)")

    async with _request_lock():
        try:
            image_paths, file_paths = await _resolve_attachments(req)
            result = await client.send_message(
                req.message,
                image_paths=image_paths or None,
                file_paths=file_paths or None,
            )
            return _build_response(result)
        except Exception as e:
            log.error(f"Chat error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


@router.post("/thread/{thread_id}/chat", response_model=ChatResponse)
async def chat_in_thread(thread_id: str, req: ChatRequest) -> ChatResponse:
    """Send a message in a specific thread. Navigates to it first."""
    client = _get_client()
    log.info(
        f"POST /thread/{thread_id}/chat — {len(req.message)} chars, "
        f"{len(req.attachments)} attachment(s)"
    )

    async with _request_lock():
        try:
            # Navigate to the thread if not already there
            current_tid = client._extract_thread_id()
            if current_tid != thread_id:
                await client.navigate_to_thread(thread_id)

            image_paths, file_paths = await _resolve_attachments(req)
            result = await client.send_message(
                req.message,
                image_paths=image_paths or None,
                file_paths=file_paths or None,
            )
            return _build_response(result)
        except Exception as e:
            log.error(f"Thread chat error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


@router.post("/thread/new", response_model=ChatResponse)
async def new_thread(req: ChatRequest) -> ChatResponse:
    """Start a new conversation and send the first message."""
    client = _get_client()
    log.info(f"POST /thread/new — {len(req.message)} chars, {len(req.attachments)} attachment(s)")

    async with _request_lock():
        try:
            await client.new_chat()
            image_paths, file_paths = await _resolve_attachments(req)
            result = await client.send_message(
                req.message,
                image_paths=image_paths or None,
                file_paths=file_paths or None,
            )
            return _build_response(result)
        except Exception as e:
            log.error(f"New thread error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


# ── Threads ─────────────────────────────────────────────────────


@router.get("/threads", response_model=ThreadListResponse)
async def list_threads() -> ThreadListResponse:
    """List recent conversation threads from the sidebar."""
    client = _get_client()
    log.info("GET /threads")

    async with _request_lock():
        try:
            raw_threads = await client.list_threads()
            threads = [
                ThreadInfo(id=t["id"], title=t["title"], url=t["url"])
                for t in raw_threads
            ]
            return ThreadListResponse(threads=threads)
        except Exception as e:
            log.error(f"Threads list error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


# ── Status ──────────────────────────────────────────────────────


@router.get("/status", response_model=StatusResponse)
async def status() -> StatusResponse:
    """Health check — returns login status and current thread."""
    try:
        client = _get_client()
        logged_in = await _browser.is_logged_in()
        tid = client._extract_thread_id()
        return StatusResponse(status="ok", logged_in=logged_in, current_thread=tid)
    except Exception:
        return StatusResponse(status="ok", logged_in=False, current_thread="")
