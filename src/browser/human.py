"""
Human-like behavior simulation — typing, clicking, delays, mouse movement.

Makes browser automation look organic to anti-bot systems.
"""

from __future__ import annotations

import asyncio
import random
import re
import time

from patchright.async_api import Page

from src.config import Config
from src.log import setup_logging

log = setup_logging("human")
_KNOWN_BLOCKING_MODALS = (
    "#modal-conversation-history-rate-limit",
    "[data-testid='modal-conversation-history-rate-limit']",
)


async def _capture_blocker_screenshot(page: Page, modal_name: str) -> str | None:
    """Save a screenshot when a known blocking modal appears."""
    try:
        Config.ensure_dirs()
        target_dir = Config.LOG_DIR / "ui-blockers"
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", modal_name).strip("_") or "modal"
        path = target_dir / f"{safe_name}_{int(time.time())}.png"
        await page.screenshot(path=str(path), full_page=False)
        return str(path)
    except Exception as exc:
        log.warning(f"Blocker screenshot failed for {modal_name}: {exc}")
        return None


async def _modal_summary(page: Page, selector: str) -> dict[str, object]:
    """Collect button labels and text snippets from a blocking modal."""
    return await page.locator(selector).first.evaluate("""
        (el) => {
            if (!el) return {};
            const text = (el.innerText || el.textContent || '').trim();
            const buttons = [...el.querySelectorAll('button')]
                .map((btn) => ({
                    text: (btn.innerText || btn.textContent || '').trim(),
                    aria: (btn.getAttribute('aria-label') || '').trim(),
                    testid: (btn.getAttribute('data-testid') || '').trim(),
                }))
                .filter((entry) => entry.text || entry.aria || entry.testid)
                .slice(0, 8);
            return {
                textSnippet: text.slice(0, 240),
                buttonHints: buttons,
            };
        }
    """)


async def _dismiss_known_blockers(page: Page) -> bool:
    """Dismiss known ChatGPT overlays that block pointer events."""
    dismissed_any = False
    for selector in _KNOWN_BLOCKING_MODALS:
        modal = page.locator(selector).first
        try:
            visible = await modal.is_visible(timeout=250)
        except Exception:
            visible = False
        if not visible:
            continue

        summary = await _modal_summary(page, selector)
        screenshot = await _capture_blocker_screenshot(page, selector)
        log.warning(
            "Blocking modal detected selector=%s screenshot=%s summary=%s",
            selector,
            screenshot or "none",
            summary,
        )

        # Escape is the least invasive first try.
        try:
            await page.keyboard.press("Escape")
            await modal.wait_for(state="hidden", timeout=1500)
            log.warning("Dismissed blocking modal via Escape: %s", selector)
            dismissed_any = True
            continue
        except Exception:
            pass

        # Fallback: click the first visible button inside the modal.
        buttons = modal.locator("button")
        try:
            count = await buttons.count()
        except Exception:
            count = 0
        for idx in range(count):
            button = buttons.nth(idx)
            try:
                if not await button.is_visible(timeout=250):
                    continue
                label = (
                    (await button.inner_text()).strip()
                    or (await button.get_attribute("aria-label") or "").strip()
                    or (await button.get_attribute("data-testid") or "").strip()
                    or f"button[{idx}]"
                )
                await button.click(timeout=2000)
                await modal.wait_for(state="hidden", timeout=2500)
                log.warning("Dismissed blocking modal via button: %s -> %s", selector, label)
                dismissed_any = True
                break
            except Exception:
                continue
    return dismissed_any


async def _editor_snapshot(page: Page, selector: str) -> dict[str, object]:
    """Capture lightweight editor state for debugging input issues."""
    return await page.locator(selector).first.evaluate("""
        (el) => ({
            tagName: el?.tagName || '',
            isConnected: !!el?.isConnected,
            isContentEditable: !!el?.isContentEditable,
            className: el?.className || '',
            ariaLabel: el?.getAttribute?.('aria-label') || '',
            textLength: typeof el?.value === 'string'
                ? el.value.length
                : (el?.isContentEditable
                    ? ((el?.textContent || '').length)
                    : ((el?.innerText || el?.textContent || '').length)),
            activeTagName: document.activeElement?.tagName || '',
            activeId: document.activeElement?.id || '',
            activeRole: document.activeElement?.getAttribute?.('role') || '',
        })
    """)


async def _read_editor_text(page: Page, selector: str) -> str:
    """Read the visible/editor text regardless of element type."""
    value = await page.locator(selector).first.evaluate("""
        (el) => {
            if (!el) return '';
            if (typeof el.value === 'string') return el.value;
            if (el.isContentEditable) return el.textContent || '';
            return el.innerText || el.textContent || '';
        }
    """)
    return value or ""


async def _set_editor_text_via_dom(
    page: Page,
    selector: str,
    text: str,
    *,
    is_contenteditable: bool,
) -> None:
    """Fallback for cases where keyboard-driven paste stalls."""
    if not is_contenteditable:
        await page.locator(selector).first.evaluate(
            """
            (el, value) => {
                if (!el) {
                    throw new Error('editor element not found');
                }

                const fire = (name, event) => {
                    try {
                        el.dispatchEvent(event);
                    } catch (_) {
                        el.dispatchEvent(new Event(name, { bubbles: true }));
                    }
                };

                el.focus();

                const isTextControl =
                    el instanceof HTMLTextAreaElement ||
                    (el instanceof HTMLInputElement &&
                        ['text', 'search', 'url', 'email', 'tel', 'password', ''].includes(
                            (el.type || '').toLowerCase()
                        ));

                if (!isTextControl) {
                    throw new Error('editor is neither text control nor contenteditable');
                }

                el.value = value;
                fire('input', new Event('input', { bubbles: true }));
                fire('change', new Event('change', { bubbles: true }));
            }
            """,
            text,
        )
        return

    chunk_size = 2048
    total_chunks = max(1, (len(text) + chunk_size - 1) // chunk_size)
    log.warning(
        "DOM fallback using chunked contenteditable insertion: len=%s chunks=%s",
        len(text),
        total_chunks,
    )

    for index in range(total_chunks):
        chunk = text[index * chunk_size:(index + 1) * chunk_size]
        await page.locator(selector).first.evaluate(
            """
            (el, payload) => {
                if (!el) {
                    throw new Error('editor element not found');
                }

                const { chunk, replace } = payload;

                const fire = (name, event) => {
                    try {
                        el.dispatchEvent(event);
                    } catch (_) {
                        el.dispatchEvent(new Event(name, { bubbles: true }));
                    }
                };

                el.focus();

                if (!el.isContentEditable) {
                    throw new Error('editor is not contenteditable');
                }

                const selection = window.getSelection();
                const range = document.createRange();
                if (replace) {
                    range.selectNodeContents(el);
                    range.deleteContents();
                } else {
                    range.selectNodeContents(el);
                    range.collapse(false);
                }
                if (selection) {
                    selection.removeAllRanges();
                    selection.addRange(range);
                }

                const textNode = document.createTextNode(chunk);
                range.insertNode(textNode);
                range.setStartAfter(textNode);
                range.collapse(true);
                if (selection) {
                    selection.removeAllRanges();
                    selection.addRange(range);
                }

                fire('input', new Event('input', { bubbles: true }));
            }
            """,
            {"chunk": chunk, "replace": index == 0},
        )
        if index == 0 or index == total_chunks - 1 or (index + 1) % 5 == 0:
            log.debug(
                "DOM fallback chunk progress: %s/%s inserted",
                index + 1,
                total_chunks,
            )
        await asyncio.sleep(0)


async def _clear_editor_text(page: Page, selector: str) -> None:
    """Force-clear any retained draft text before typing a new prompt."""
    existing_text = await _read_editor_text(page, selector)
    if not existing_text:
        return

    log.warning(f"Clearing retained editor draft before paste; existing_len={len(existing_text)}")
    await page.locator(selector).first.evaluate(
        """
        (el) => {
            if (!el) {
                throw new Error('editor element not found');
            }

            const fire = (name, event) => {
                try {
                    el.dispatchEvent(event);
                } catch (_) {
                    el.dispatchEvent(new Event(name, { bubbles: true }));
                }
            };

            el.focus();

            const isTextControl =
                el instanceof HTMLTextAreaElement ||
                (el instanceof HTMLInputElement &&
                    ['text', 'search', 'url', 'email', 'tel', 'password', ''].includes(
                        (el.type || '').toLowerCase()
                    ));

            if (isTextControl) {
                el.value = '';
                fire('input', new InputEvent('input', {
                    bubbles: true,
                    cancelable: true,
                    inputType: 'deleteContentBackward',
                    data: null,
                }));
                fire('change', new Event('change', { bubbles: true }));
                return;
            }

            if (!el.isContentEditable) {
                throw new Error('editor is neither text control nor contenteditable');
            }

            const selection = window.getSelection();
            const range = document.createRange();
            range.selectNodeContents(el);
            range.deleteContents();
            range.collapse(true);
            if (selection) {
                selection.removeAllRanges();
                selection.addRange(range);
            }

            el.textContent = '';
            fire('input', new InputEvent('input', {
                bubbles: true,
                cancelable: true,
                inputType: 'deleteContentBackward',
                data: null,
            }));
        }
        """
    )

    cleared_text = await _read_editor_text(page, selector)
    if cleared_text:
        raise RuntimeError(
            f"Editor clear failed before paste: expected empty editor, got {len(cleared_text)} chars"
        )


def _normalize_editor_verification_text(text: str) -> str:
    """Normalize editor text for semantic verification across contenteditable quirks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _compact_editor_verification_text(text: str) -> str:
    """Remove all whitespace for final fallback equivalence checks."""
    return re.sub(r"\s+", "", _normalize_editor_verification_text(text))


async def random_delay(min_ms: int | None = None, max_ms: int | None = None) -> None:
    """Sleep for a random duration (milliseconds)."""
    lo = min_ms or Config.THINKING_PAUSE_MIN
    hi = max_ms or Config.THINKING_PAUSE_MAX
    ms = random.randint(lo, hi)
    log.debug(f"Random delay: {ms}ms")
    await asyncio.sleep(ms / 1000)


async def human_type(page: Page, selector: str, text: str) -> None:
    """
    Paste text all at once into the input field.

    Uses keyboard.insert_text() which behaves like a clipboard paste —
    fast and reliable, avoids issues with per-character typing on
    contenteditable divs.
    """
    await _dismiss_known_blockers(page)
    element = page.locator(selector).first
    try:
        await element.focus()
    except Exception:
        pass
    snapshot = await _editor_snapshot(page, selector)
    if str(snapshot.get("activeId") or "") != "prompt-textarea":
        try:
            await element.click(timeout=3000)
        except Exception as exc:
            log.warning(f"Editor click failed before paste: {exc}; retrying after blocker dismissal")
            await _dismiss_known_blockers(page)
            await element.focus()
    # Small pause after focusing (human would take a moment)
    await asyncio.sleep(random.uniform(0.2, 0.5))

    snapshot = await _editor_snapshot(page, selector)
    log.debug(
        "Editor focused: "
        f"tag={snapshot.get('tagName')} "
        f"contenteditable={snapshot.get('isContentEditable')} "
        f"connected={snapshot.get('isConnected')} "
        f"active={snapshot.get('activeTagName')}#{snapshot.get('activeId')} "
        f"role={snapshot.get('activeRole')} "
        f"existing_len={snapshot.get('textLength')}"
    )

    await _clear_editor_text(page, selector)

    log.debug(f"Pasting {len(text)} chars into {selector}")
    input_method = "keyboard.insert_text"
    try:
        await asyncio.wait_for(page.keyboard.insert_text(text), timeout=8)
        log.debug("Keyboard paste returned")
    except asyncio.TimeoutError:
        input_method = "dom_fallback_after_keyboard_timeout"
        log.warning("keyboard.insert_text timed out after 8s; falling back to DOM insertion")
        await _set_editor_text_via_dom(
            page,
            selector,
            text,
            is_contenteditable=bool(snapshot.get("isContentEditable")),
        )
    except Exception as exc:
        input_method = "dom_fallback_after_keyboard_error"
        log.warning(f"keyboard.insert_text failed: {exc}; falling back to DOM insertion")
        await _set_editor_text_via_dom(
            page,
            selector,
            text,
            is_contenteditable=bool(snapshot.get("isContentEditable")),
        )

    final_text = await _read_editor_text(page, selector)
    log.debug(
        f"Paste complete via {input_method}; editor_len={len(final_text)}"
    )
    expected_normalized = _normalize_editor_verification_text(text)
    final_normalized = _normalize_editor_verification_text(final_text)
    if final_normalized != expected_normalized:
        expected_compact = _compact_editor_verification_text(text)
        final_compact = _compact_editor_verification_text(final_text)
        if final_compact != expected_compact:
            raise RuntimeError(
                "Editor content mismatch after paste: "
                f"expected_len={len(text)} final_len={len(final_text)} "
                f"expected_normalized_len={len(expected_normalized)} "
                f"final_normalized_len={len(final_normalized)} "
                f"expected_compact_len={len(expected_compact)} "
                f"final_compact_len={len(final_compact)}"
            )
        log.warning(
            "Editor text compact-match despite whitespace normalization differences: "
            f"expected_len={len(text)} final_len={len(final_text)}"
        )
    if final_text != text:
        log.warning(
            "Editor text normalized match despite raw formatting differences: "
            f"expected_len={len(text)} final_len={len(final_text)}"
        )


async def human_click(page: Page, selector: str) -> None:
    """
    Click an element with human-like behavior:
    1. Hover over element (triggers mouseover)
    2. Brief pause
    3. Click

    Uses .first to handle cases where multiple elements match.
    """
    await _dismiss_known_blockers(page)
    element = page.locator(selector).first
    try:
        await element.hover()
        await asyncio.sleep(random.uniform(0.1, 0.3))
        await element.click()
    except Exception as exc:
        log.warning(f"Click failed for {selector}: {exc}; retrying after blocker dismissal")
        await _dismiss_known_blockers(page)
        await element.hover()
        await asyncio.sleep(random.uniform(0.1, 0.3))
        await element.click()
    log.debug(f"Human-clicked: {selector}")


async def idle_mouse_movement(page: Page) -> None:
    """
    Simulate idle mouse movement — small random movements to look alive.
    Call this periodically while waiting for responses.
    """
    try:
        viewport = page.viewport_size
        if viewport:
            x = random.randint(100, viewport["width"] - 100)
            y = random.randint(100, viewport["height"] - 100)
            await page.mouse.move(x, y, steps=random.randint(5, 15))
            log.debug(f"Idle mouse move to ({x}, {y})")
    except Exception:
        pass  # Non-critical — don't break the flow


async def thinking_pause() -> None:
    """Simulate a 'thinking' pause before the user starts typing."""
    ms = random.randint(Config.THINKING_PAUSE_MIN, Config.THINKING_PAUSE_MAX)
    log.debug(f"Thinking pause: {ms}ms")
    await asyncio.sleep(ms / 1000)
