"""
Response completion detector — knows when ChatGPT has finished streaming.

Primary strategy: Wait for the COPY BUTTON to appear on the last assistant
message. This is the most reliable signal because ChatGPT only shows the
copy button after the response is fully generated.

Fallback strategies:
1. Stop button lifecycle (appear → disappear)
2. Text stability polling
"""

from __future__ import annotations

import asyncio
import json
import re
import time

from patchright.async_api import Page

from src.selectors import Selectors
from src.browser.human import idle_mouse_movement
from src.log import setup_logging
from src.config import Config

log = setup_logging("detector")
_STALL_DIAGNOSTIC_THRESHOLDS_SEC = (10, 20, 30)


async def _collect_response_debug_state(
    page: Page,
    *,
    stage: str,
    elapsed_s: int,
    expected_msg_count: int | None = None,
    pre_copy_count: int | None = None,
) -> dict[str, object]:
    """Collect a compact DOM summary for stalled response detection."""
    state = await page.evaluate(
        """
        ({ stopSelectors, expectedMsgCount, preCopyCount }) => {
            const stopButtons = stopSelectors
                .map((selector) => {
                    try {
                        return [...document.querySelectorAll(selector)];
                    } catch (_) {
                        return [];
                    }
                })
                .flat();
            const visibleStopButtons = stopButtons.filter((node) => {
                const rect = node.getBoundingClientRect();
                const style = window.getComputedStyle(node);
                return rect.width > 0 &&
                    rect.height > 0 &&
                    style.visibility !== 'hidden' &&
                    style.display !== 'none';
            });

            const assistantMsgs = [...document.querySelectorAll('[data-message-author-role="assistant"]')];
            const agentTurns = [...document.querySelectorAll('.agent-turn')];
            const articles = [...document.querySelectorAll('article')];
            const copyButtons = [...document.querySelectorAll(
                'button[data-testid="copy-turn-action-button"], button[aria-label="Copy response"], button[aria-label="Copy"]'
            )];
            const responseTurns = [...document.querySelectorAll('article, .agent-turn')];
            const lastTurn = responseTurns.length > 0 ? responseTurns[responseTurns.length - 1] : null;

            const summarizeButtons = (root) => {
                if (!root) return [];
                return [...root.querySelectorAll('button')]
                    .map((btn) => (
                        btn.getAttribute('aria-label') ||
                        btn.getAttribute('data-testid') ||
                        btn.innerText ||
                        btn.textContent ||
                        ''
                    ).trim())
                    .filter(Boolean)
                    .slice(0, 8);
            };

            const latestTurn = !lastTurn ? null : {
                tagName: lastTurn.tagName || '',
                className: lastTurn.className || '',
                textSnippet: (lastTurn.innerText || lastTurn.textContent || '').trim().slice(0, 240),
                textLength: ((lastTurn.innerText || lastTurn.textContent || '').trim()).length,
                copyButtons: lastTurn.querySelectorAll(
                    'button[data-testid="copy-turn-action-button"], button[aria-label="Copy response"], button[aria-label="Copy"]'
                ).length,
                responseActions: !!lastTurn.querySelector('[aria-label="Response actions"]'),
                feedbackActions: !!lastTurn.querySelector(
                    'button[data-testid="good-image-turn-action-button"], button[data-testid="bad-image-turn-action-button"]'
                ),
                imageCount: lastTurn.querySelectorAll('img').length,
                buttonHints: summarizeButtons(lastTurn),
            };

            const prompt = document.querySelector('#prompt-textarea');
            const promptText = prompt
                ? (prompt.innerText || prompt.textContent || '')
                : '';

            return {
                url: location.href,
                title: document.title || '',
                readyState: document.readyState || '',
                expectedMsgCount,
                preCopyCount,
                assistantCount: assistantMsgs.length,
                articleCount: articles.length,
                agentTurnCount: agentTurns.length,
                copyButtonCount: copyButtons.length,
                visibleStopButtonCount: visibleStopButtons.length,
                promptLength: promptText.length,
                activeElementTag: document.activeElement?.tagName || '',
                activeElementId: document.activeElement?.id || '',
                latestTurn,
            };
        }
        """,
        {
            "stopSelectors": Selectors.STOP_BUTTON,
            "expectedMsgCount": expected_msg_count,
            "preCopyCount": pre_copy_count,
        },
    )
    return {
        "stage": stage,
        "elapsed_s": elapsed_s,
        **(state or {}),
    }


async def _capture_stall_screenshot(page: Page, *, stage: str, elapsed_s: int) -> str | None:
    """Capture a screenshot for a stalled response-detection stage."""
    try:
        Config.ensure_dirs()
        target_dir = Config.LOG_DIR / "detector-stalls"
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_stage = re.sub(r"[^a-zA-Z0-9_-]+", "_", stage).strip("_") or "stall"
        filename = f"{safe_stage}_{elapsed_s}s_{int(time.time())}.png"
        path = target_dir / filename
        await page.screenshot(path=str(path), full_page=False)
        return str(path)
    except Exception as exc:
        log.warning(f"Stall screenshot failed at stage={stage} elapsed={elapsed_s}s: {exc}")
        return None


async def _emit_stall_diagnostics(
    page: Page,
    *,
    stage: str,
    elapsed_s: int,
    reported_thresholds: set[int],
    expected_msg_count: int | None = None,
    pre_copy_count: int | None = None,
) -> None:
    """Log DOM/screenshot diagnostics once per threshold while waiting."""
    thresholds = [
        threshold for threshold in _STALL_DIAGNOSTIC_THRESHOLDS_SEC
        if elapsed_s >= threshold and threshold not in reported_thresholds
    ]
    if not thresholds:
        return

    state = await _collect_response_debug_state(
        page,
        stage=stage,
        elapsed_s=elapsed_s,
        expected_msg_count=expected_msg_count,
        pre_copy_count=pre_copy_count,
    )
    screenshot_path = await _capture_stall_screenshot(page, stage=stage, elapsed_s=elapsed_s)
    for threshold in thresholds:
        reported_thresholds.add(threshold)
        log.warning(
            "Stall diagnostic threshold=%ss stage=%s screenshot=%s state=%s",
            threshold,
            stage,
            screenshot_path or "none",
            json.dumps(state, ensure_ascii=True, sort_keys=True),
        )


async def count_assistant_messages(page: Page) -> int:
    """
    Count assistant messages on the page.

    Includes both standard text responses (data-message-author-role="assistant")
    and image/agent turns (which use class="agent-turn" without the role attr).
    """
    count = await page.evaluate("""
        () => {
            const candidates = document.querySelectorAll(
                '[data-message-author-role="assistant"], .agent-turn, div[id^="image-"]'
            );
            const turns = new Set();

            const findTurnContainer = (el) => {
                let cur = el;
                for (let i = 0; cur && i < 15; i++, cur = cur.parentElement) {
                    if (
                        cur.tagName === 'ARTICLE' ||
                        cur.classList?.contains('agent-turn') ||
                        cur.getAttribute?.('data-message-author-role') === 'assistant'
                    ) {
                        return cur;
                    }
                }
                return el;
            };

            for (const el of candidates) {
                turns.add(findTurnContainer(el));
            }

            return turns.size;
        }
    """)
    return count or 0


async def _latest_response_turn_state(page: Page) -> dict[str, object]:
    """
    Capture the latest assistant/image turn plus a stable turn count.

    This is used to distinguish a genuinely new post-send turn from the
    pre-send turn that was already visible before we submitted the prompt.
    """
    state = await page.evaluate("""
        () => {
            const findTurnContainer = (el) => {
                let cur = el;
                for (let i = 0; cur && i < 15; i++, cur = cur.parentElement) {
                    if (
                        cur.tagName === 'ARTICLE' ||
                        cur.classList?.contains('agent-turn') ||
                        cur.getAttribute?.('data-message-author-role') === 'assistant'
                    ) {
                        return cur;
                    }
                }
                return el;
            };

            const candidates = document.querySelectorAll(
                '[data-message-author-role="assistant"], .agent-turn, div[id^="image-"], article'
            );
            const seen = new Set();
            const turns = [];
            for (const el of candidates) {
                const turn = findTurnContainer(el);
                if (!turn || seen.has(turn)) continue;
                seen.add(turn);
                turns.push(turn);
            }

            const last = turns.length > 0 ? turns[turns.length - 1] : null;
            const text = last ? ((last.innerText || last.textContent || '').trim()) : '';
            const buttonHints = last
                ? [...last.querySelectorAll('button')]
                    .map((btn) => (
                        btn.getAttribute('aria-label') ||
                        btn.getAttribute('data-testid') ||
                        btn.innerText ||
                        btn.textContent ||
                        ''
                    ).trim())
                    .filter(Boolean)
                    .slice(0, 8)
                : [];
            return {
                turnCount: turns.length,
                text,
                textLength: text.length,
                buttonHints,
                copyButtons: last ? last.querySelectorAll(
                    'button[data-testid="copy-turn-action-button"], button[aria-label="Copy response"], button[aria-label="Copy"]'
                ).length : 0,
                hasResponseActions: !!last?.querySelector('[aria-label="Response actions"]'),
                hasFeedbackActions: !!last?.querySelector(
                    'button[data-testid="good-image-turn-action-button"], button[data-testid="bad-image-turn-action-button"]'
                ),
                imageCount: last ? last.querySelectorAll('img').length : 0,
            };
        }
    """)
    return state or {
        "turnCount": 0,
        "text": "",
        "textLength": 0,
        "buttonHints": [],
        "copyButtons": 0,
        "hasResponseActions": False,
        "hasFeedbackActions": False,
        "imageCount": 0,
    }


def _is_terminal_error_turn(turn_state: dict[str, object]) -> bool:
    """Detect ChatGPT-rendered terminal error turns that will never stream further."""
    text = str(turn_state.get("text") or "").strip().lower()
    button_hints = [str(item).strip().lower() for item in (turn_state.get("buttonHints") or [])]
    if not text:
        return False

    error_phrases = (
        "you've hit your limit",
        "you have hit your limit",
        "please try again later",
        "something went wrong",
        "there was an error",
        "network error",
        "unable to load conversation",
    )
    if any(phrase in text for phrase in error_phrases):
        return True

    return any(
        hint in {
            "regenerate-thread-error-button",
            "retry",
            "try again",
        }
        for hint in button_hints
    )


async def _detect_image_in_latest_turn(page: Page) -> bool:
    """
    Check if the latest conversation turn contains a generated image.

    ChatGPT DALL-E image responses don't have data-message-author-role.
    They appear in the last article turn with img[alt="Generated image"]
    or inside a div[id^="image-"] container.
    """
    return await page.evaluate("""
        () => {
            const turns = [
                ...document.querySelectorAll('article, .agent-turn')
            ];
            const last = turns.length > 0 ? turns[turns.length - 1] : document.body;
            if (!last) return false;

            // Check for generated images
            const imgs = last.querySelectorAll(
                'img[alt="Generated image"], img[alt^="Generated image:"]'
            );
            if (imgs.length > 0) return true;

            // Check for image containers
            const containers = last.querySelectorAll('div[id^="image-"]');
            if (containers.length > 0) return true;

            // Check for large images from chatgpt backend
            const allImgs = last.querySelectorAll('img');
            for (const img of allImgs) {
                const w = img.naturalWidth || img.width || 0;
                const src = img.src || '';
                if (w > 200 && (
                    src.includes('backend-api/estuary') ||
                    src.includes('chatgpt.com') && w > 500
                )) {
                    return true;
                }
            }

            return false;
        }
    """) or False


async def _latest_image_turn_state(page: Page) -> dict[str, object]:
    """
    Inspect the latest assistant/image turn for generated-image readiness.

    A visible generated image is not sufficient to consider the response done.
    ChatGPT may render the image card before the turn's response actions appear
    and before the image has fully settled. We treat response-action controls as
    the strongest completion signal for image turns.
    """
    state = await page.evaluate("""
        () => {
            const looksLikeGeneratedImage = (img) => {
                const rect = img.getBoundingClientRect();
                const width = Math.max(rect.width || 0, img.naturalWidth || 0, img.width || 0);
                const height = Math.max(rect.height || 0, img.naturalHeight || 0, img.height || 0);
                const src = (img.currentSrc || img.src || img.getAttribute('src') || '').trim();
                const alt = (img.alt || '').trim().toLowerCase();
                if (!src || width < 160 || height < 160) return false;
                return (
                    src.includes('backend-api/estuary') ||
                    src.includes('chatgpt.com') ||
                    src.includes('openai.com') ||
                    alt.startsWith('generated image')
                );
            };

            const turns = [...document.querySelectorAll('article, .agent-turn')];
            const last = turns.length > 0 ? turns[turns.length - 1] : null;
            if (!last) {
                return {
                    hasImage: false,
                    imageSrc: '',
                    imageWidth: 0,
                    imageHeight: 0,
                    turnText: '',
                    hasCopyAction: false,
                    hasFeedbackActions: false,
                    hasResponseActions: false,
                };
            }

            const images = [...last.querySelectorAll('img')].filter(looksLikeGeneratedImage);
            images.sort((a, b) => {
                const aRect = a.getBoundingClientRect();
                const bRect = b.getBoundingClientRect();
                return (bRect.width * bRect.height) - (aRect.width * aRect.height);
            });

            const primary = images[0] || null;
            const rect = primary ? primary.getBoundingClientRect() : { width: 0, height: 0 };
            const naturalWidth = primary ? (primary.naturalWidth || primary.width || 0) : 0;
            const naturalHeight = primary ? (primary.naturalHeight || primary.height || 0) : 0;

            return {
                hasImage: !!primary,
                imageSrc: primary ? (primary.currentSrc || primary.src || '').trim() : '',
                imageWidth: Math.max(rect.width || 0, naturalWidth),
                imageHeight: Math.max(rect.height || 0, naturalHeight),
                turnText: (last.innerText || '').trim().slice(0, 200),
                hasCopyAction: !!last.querySelector(
                    'button[data-testid="copy-turn-action-button"], button[aria-label="Copy response"], button[aria-label="Copy"]'
                ),
                hasFeedbackActions: !!last.querySelector(
                    'button[data-testid="good-image-turn-action-button"], button[data-testid="bad-image-turn-action-button"]'
                ),
                hasResponseActions: !!last.querySelector('[aria-label="Response actions"]'),
            };
        }
    """)
    return state or {}


async def _stop_button_visible(page: Page) -> bool:
    """Return True if ChatGPT is still showing a generating/stop control."""
    stop_selector = ", ".join(Selectors.STOP_BUTTON)
    try:
        return await page.locator(stop_selector).is_visible(timeout=250)
    except Exception:
        return False


async def _wait_for_image_turn_ready(page: Page, timeout_ms: int) -> bool:
    """
    Wait until an image turn looks complete, not merely visible.

    Preferred signal: terminal image actions such as copy/feedback are present
    on the image turn. Fallback: the primary image stays stable for several
    polls after the stop button is gone and the turn no longer looks like it is
    still refining.
    """
    elapsed = 0
    poll_interval = 1.0
    stable_required = 6
    stale_refining_stable_required = 12
    stale_refining_age_sec = 20
    stable_count = 0
    last_signature: tuple[str, int, int] | None = None
    first_image_seen_at: float | None = None

    while elapsed * 1000 < timeout_ms:
        state = await _latest_image_turn_state(page)
        if not state.get("hasImage"):
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
            continue

        if first_image_seen_at is None:
            first_image_seen_at = elapsed

        signature = (
            str(state.get("imageSrc") or ""),
            int(state.get("imageWidth") or 0),
            int(state.get("imageHeight") or 0),
        )
        if signature == last_signature and signature[0]:
            stable_count += 1
        else:
            stable_count = 1
            last_signature = signature

        has_terminal_actions = bool(
            state.get("hasCopyAction") or state.get("hasFeedbackActions")
        )
        stop_visible = await _stop_button_visible(page)
        turn_text = str(state.get("turnText") or "").strip().lower()
        still_refining = (
            "creating image" in turn_text or
            "refining" in turn_text or
            "rendering" in turn_text
        )

        if has_terminal_actions and stable_count >= 2:
            log.debug(
                "Image turn ready via terminal image actions "
                f"(stable={stable_count}, stop_visible={stop_visible})"
            )
            return True

        image_age = elapsed - (first_image_seen_at or 0)
        stale_refining_ready = (
            not stop_visible and
            still_refining and
            stable_count >= stale_refining_stable_required and
            image_age >= stale_refining_age_sec
        )

        if (
            not stop_visible and
            stable_count >= stable_required and
            image_age >= 8 and
            (not still_refining or stale_refining_ready)
        ):
            log.debug(
                "Image turn ready via stable image fallback "
                f"(stable={stable_count}, stop_visible={stop_visible}, "
                f"still_refining={still_refining}, src={signature[0][:80]})"
            )
            return True

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.warning("Image detected, but turn never reached a ready state before timeout")
    return False


async def _count_copy_buttons(page: Page) -> int:
    """
    Count copy buttons that belong to ASSISTANT messages only.

    ChatGPT may also show copy/edit buttons on user turns, so we must
    only count buttons that are within an assistant turn container.
    Uses JavaScript to walk the DOM and check the context of each button.
    """
    count = await page.evaluate("""
        () => {
            // Find all copy buttons on the page
            const buttons = document.querySelectorAll(
                'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
            );
            let assistantCount = 0;
            for (const btn of buttons) {
                const turn = btn.closest('.agent-turn, article, [data-message-author-role]');
                if (!turn) continue;

                const isAssistant =
                    turn.classList?.contains('agent-turn') ||
                    turn.getAttribute?.('data-message-author-role') === 'assistant' ||
                    !!turn.querySelector?.('[data-message-author-role="assistant"], .agent-turn');

                if (isAssistant) {
                    assistantCount++;
                }
            }
            return assistantCount;
        }
    """)
    return count or 0


async def wait_for_response_complete(
    page: Page,
    expected_msg_count: int | None = None,
    timeout_ms: int | None = None,
) -> bool:
    """
    Wait until ChatGPT finishes generating its response.

    Strategy (in order):
    1. Count copy buttons before. Wait for a NEW copy button to appear.
       The copy button only shows after the response is fully streamed.
    2. If copy-button detection fails, use stop-button lifecycle.
    3. If that also fails, fall back to text stability polling.

    Returns True if response completed, False if timed out.
    """
    timeout = timeout_ms or Config.RESPONSE_TIMEOUT
    log.info(f"Waiting for response (timeout: {timeout}ms)...")

    # Count copy buttons BEFORE the response starts
    pre_copy_count = await _count_copy_buttons(page)
    log.debug(f"Copy buttons before send: {pre_copy_count}")
    pre_turn_state = await _latest_response_turn_state(page)
    pre_turn_count = int(pre_turn_state.get("turnCount") or 0)
    pre_turn_text = str(pre_turn_state.get("text") or "")
    log.debug(
        "Response turns before send: "
        f"{pre_turn_count}; latest_turn_len={len(pre_turn_text)}"
    )

    # Phase 0: Wait for a new assistant message OR image turn to appear
    if expected_msg_count is not None:
        log.debug(f"Waiting for assistant message #{expected_msg_count}...")
        waited = 0
        while waited < 30000:
            current_count = await count_assistant_messages(page)
            if current_count >= expected_msg_count:
                log.debug(f"New assistant message appeared (count: {current_count})")
                break
            await asyncio.sleep(0.5)
            waited += 500

    # Strategy 1: Wait for a NEW copy button OR an image (definitive signals)
    log.debug("Waiting for new copy button or image...")
    completed = await _wait_for_copy_button_or_image(
        page,
        pre_copy_count,
        timeout,
        expected_msg_count=expected_msg_count,
        pre_turn_count=pre_turn_count,
    )
    if completed == "copy":
        log.info("Response complete — copy button appeared")
        return True
    elif completed == "image":
        log.info("Response complete — generated image detected")
        return True
    elif completed == "ready_turn":
        log.info("Response complete — latest turn already shows completion controls")
        return True
    elif completed == "error_turn":
        log.warning("Response ended with a terminal ChatGPT error turn")
        return True

    # Strategy 2: Stop button lifecycle (fallback)
    log.info("Copy button not detected, trying stop-button strategy...")
    try:
        result = await _wait_via_stop_button(page, timeout)
        if result:
            # Double-check with a quick copy-button check
            await asyncio.sleep(2)
            post_copy = await _count_copy_buttons(page)
            if post_copy > pre_copy_count:
                log.info("Confirmed via copy button after stop-button strategy")
            return True
    except Exception as e:
        log.debug(f"Stop button strategy failed: {e}")

    # Strategy 3: Text stability (last resort)
    log.info("Falling back to text-stability detection...")
    try:
        return await _wait_via_text_stability(
            page,
            timeout,
            baseline_turn_count=pre_turn_count,
            baseline_text=pre_turn_text,
        )
    except Exception as e:
        log.error(f"All strategies failed: {e}")
        return False


async def _wait_for_copy_button_or_image(
    page: Page,
    pre_count: int,
    timeout_ms: int,
    *,
    expected_msg_count: int | None = None,
    pre_turn_count: int | None = None,
) -> str | None:
    """
    Wait for either:
    - A new copy button (text response completed), OR
    - A generated image (DALL-E image response completed)

    Returns "copy", "image", or None if timed out.
    """
    elapsed = 0
    poll_interval = 1.0  # seconds
    heartbeat = 10
    reported_thresholds: set[int] = set()

    while elapsed * 1000 < timeout_ms:
        # Check for new copy button
        current_count = await _count_copy_buttons(page)
        if current_count > pre_count:
            log.debug(f"New copy button detected (was {pre_count}, now {current_count})")
            return "copy"

        if pre_turn_count is not None:
            latest_turn = await _latest_response_turn_state(page)
            current_turn_count = int(latest_turn.get("turnCount") or 0)
            has_copy = int(latest_turn.get("copyButtons") or 0) > 0
            has_actions = bool(latest_turn.get("hasResponseActions")) or bool(
                latest_turn.get("hasFeedbackActions")
            )
            if current_turn_count > pre_turn_count and (has_copy or has_actions):
                log.debug(
                    "Latest turn looks complete despite flat scoped copy count: "
                    f"pre_turn_count={pre_turn_count} "
                    f"current_turn_count={current_turn_count} "
                    f"turn_copy_buttons={latest_turn.get('copyButtons')} "
                    f"response_actions={latest_turn.get('hasResponseActions')} "
                    f"feedback_actions={latest_turn.get('hasFeedbackActions')}"
                )
                return "ready_turn"
            if current_turn_count > pre_turn_count and _is_terminal_error_turn(latest_turn):
                log.warning(
                    "Latest turn is a terminal error turn: "
                    f"text={str(latest_turn.get('text') or '')[:160]!r} "
                    f"button_hints={latest_turn.get('buttonHints')}"
                )
                return "error_turn"

        # Check for generated image in latest turn
        has_image = await _detect_image_in_latest_turn(page)
        if has_image:
            log.debug("Generated image detected; waiting for image turn to settle...")
            remaining_ms = max(timeout_ms - int(elapsed * 1000), 5000)
            ready = await _wait_for_image_turn_ready(page, min(remaining_ms, 30000))
            if ready:
                log.debug("Generated image detected in latest turn")
                return "image"

        await _emit_stall_diagnostics(
            page,
            stage="copy_or_image_wait",
            elapsed_s=int(elapsed),
            reported_thresholds=reported_thresholds,
            expected_msg_count=expected_msg_count,
            pre_copy_count=pre_count,
        )

        if elapsed > 0 and elapsed % heartbeat == 0:
            log.debug(f"Still waiting for copy button or image... ({int(elapsed)}s)")
            await idle_mouse_movement(page)

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.warning(f"Neither copy button nor image found after {int(elapsed)}s")
    return None


async def _wait_via_stop_button(page: Page, timeout_ms: int) -> bool:
    """
    Wait for the stop button to appear (response started), then disappear
    (response finished).
    """
    stop_selector = ", ".join(Selectors.STOP_BUTTON)
    log.debug("Waiting for stop button to appear...")

    try:
        await page.wait_for_selector(stop_selector, state="visible", timeout=15000)
        log.info("Stop button appeared — response is streaming")
    except Exception:
        log.debug("Stop button never appeared (short response or selector changed)")
        return False

    log.debug("Waiting for stop button to disappear...")
    heartbeat_interval = 10
    elapsed = 0
    reported_thresholds: set[int] = set()

    while elapsed * 1000 < timeout_ms:
        try:
            await page.wait_for_selector(
                stop_selector, state="hidden", timeout=heartbeat_interval * 1000
            )
            log.info("Stop button disappeared — streaming done")
            return True
        except Exception:
            elapsed += heartbeat_interval
            await _emit_stall_diagnostics(
                page,
                stage="stop_button_wait",
                elapsed_s=int(elapsed),
                reported_thresholds=reported_thresholds,
            )
            log.debug(f"Still streaming... ({elapsed}s elapsed)")
            await idle_mouse_movement(page)

    log.warning(f"Timed out after {elapsed}s waiting for stop button")
    return False


async def _wait_via_text_stability(
    page: Page,
    timeout_ms: int,
    *,
    baseline_turn_count: int | None = None,
    baseline_text: str | None = None,
) -> bool:
    """
    Last resort: Poll the last assistant message text and wait until
    it stops changing for 5 consecutive seconds.

    If a baseline turn/text is provided, we refuse to treat the unchanged
    pre-send turn as a completed response.
    """
    stable_count = 0
    required_stable = 5  # 5 consecutive stable seconds
    last_text = baseline_text or ""
    elapsed = 0
    poll_interval = 1.0
    reported_thresholds: set[int] = set()

    while elapsed * 1000 < timeout_ms:
        try:
            current_state = await _latest_response_turn_state(page)
            current_turn_count = int(current_state.get("turnCount") or 0)
            current_text = str(current_state.get("text") or "")

            saw_new_turn = baseline_turn_count is not None and current_turn_count > baseline_turn_count
            saw_new_text = baseline_text is not None and current_text != baseline_text
            has_progress = saw_new_turn or saw_new_text

            if not has_progress:
                stable_count = 0
            elif current_text == last_text and len(current_text) > 0:
                stable_count += 1
                log.debug(f"Text stable ({stable_count}/{required_stable})")
                if stable_count >= required_stable:
                    log.info("Response text stabilized — complete")
                    return True
            else:
                stable_count = 0
                last_text = current_text
        except Exception as e:
            log.debug(f"Polling error: {e}")

        await _emit_stall_diagnostics(
            page,
            stage="text_stability_wait",
            elapsed_s=int(elapsed),
            reported_thresholds=reported_thresholds,
        )
        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    log.warning(f"Text stability timed out after {int(elapsed)}s")
    return False


async def extract_last_response_via_copy(page: Page) -> str:
    """
    Extract the last assistant response by clicking the copy button.

    This is the most reliable extraction method because:
    - It copies the exact markdown content (tables, code blocks, formatting)
    - It's what the user would get if they clicked "Copy" manually
    - It works regardless of how the DOM renders the content

    For image responses (no copy button), falls back to DOM text extraction
    from the turn container.

    Falls back to DOM text extraction if copy button approach fails.
    """
    log.debug("Attempting extraction via copy button...")

    try:
        # Strategy A: Find the last assistant message, then locate the copy
        # button near it. ChatGPT structures each turn as an article element.
        last_assistant = None
        for selector in Selectors.ASSISTANT_MESSAGE:
            elements = await page.query_selector_all(selector)
            if elements:
                last_assistant = elements[-1]
                break

        # If no standard assistant message, check for agent turns
        if not last_assistant:
            agents = await page.query_selector_all(".agent-turn")
            if agents:
                last_assistant = agents[-1]

        if last_assistant:
            # Grant clipboard permissions BEFORE clicking
            await page.context.grant_permissions(["clipboard-read", "clipboard-write"])
            await page.evaluate("navigator.clipboard.writeText('')")

            # The copy button lives in the same turn container as the message.
            # Walk up to the closest article/turn container, then find the copy
            # button inside it.
            copy_button = await page.evaluate("""
                (assistantEl) => {
                    // Walk up to find the turn/article wrapper
                    let container = assistantEl;
                    for (let i = 0; i < 10; i++) {
                        if (!container.parentElement) break;
                        container = container.parentElement;
                        // ChatGPT wraps each turn in an article or a div with data-testid
                        if (container.tagName === 'ARTICLE' ||
                            container.getAttribute('data-testid')?.includes('conversation-turn')) {
                            break;
                        }
                    }
                    // Find copy button within this container
                    const btn = container.querySelector(
                        'button[data-testid="copy-turn-action-button"], button[aria-label="Copy"]'
                    );
                    if (btn) {
                        btn.click();
                        return true;
                    }
                    return false;
                }
            """, last_assistant)

            if copy_button:
                await asyncio.sleep(0.8)

                content = await page.evaluate("navigator.clipboard.readText()")
                if content and content.strip():
                    log.info(f"Extracted via copy button (scoped): {len(content)} chars")
                    return content.strip()
                else:
                    log.debug("Clipboard empty after scoped copy button click")

        # Strategy B: Fallback — try clicking all copy buttons, take the last one
        # that belongs to an assistant message
        for selector in Selectors.COPY_BUTTON:
            buttons = await page.query_selector_all(selector)
            if buttons:
                # Grant clipboard permissions first
                await page.context.grant_permissions(["clipboard-read", "clipboard-write"])

                # Try from last button backwards
                for btn in reversed(buttons):
                    await page.evaluate("navigator.clipboard.writeText('')")
                    await page.evaluate("btn => btn.click()", btn)
                    await asyncio.sleep(0.8)

                    content = await page.evaluate("navigator.clipboard.readText()")
                    if content and content.strip():
                        log.info(f"Extracted via copy button (fallback): {len(content)} chars")
                        return content.strip()

    except Exception as e:
        log.warning(f"Copy button extraction failed: {e}")

    # Fallback: DOM text extraction
    log.info("Falling back to DOM text extraction...")
    return await _extract_via_dom(page)


async def _extract_via_dom(page: Page) -> str:
    """
    Fallback extraction: read innerText from the last assistant message DOM.
    Handles both standard messages and agent/image turns.
    """
    # Try standard assistant markdown containers
    for selector in Selectors.ASSISTANT_MARKDOWN:
        try:
            elements = await page.query_selector_all(selector)
            if elements:
                last = elements[-1]
                text = await last.inner_text()
                if text and text.strip():
                    log.debug(f"Extracted via DOM ({selector}): {len(text)} chars")
                    return text.strip()
        except Exception:
            continue

    # Try standard assistant messages
    for selector in Selectors.ASSISTANT_MESSAGE:
        try:
            elements = await page.query_selector_all(selector)
            if elements:
                last = elements[-1]
                text = await last.inner_text()
                if text and text.strip():
                    log.debug(f"Extracted via DOM ({selector}): {len(text)} chars")
                    return text.strip()
        except Exception:
            continue

    # Try agent turns (image/tool responses)
    try:
        agents = await page.query_selector_all(".agent-turn")
        if agents:
            last = agents[-1]
            text = await last.inner_text()
            if text and text.strip():
                log.debug(f"Extracted via DOM (.agent-turn): {len(text)} chars")
                return text.strip()
    except Exception:
        pass

    # Last resort: try last article's text
    try:
        text = await page.evaluate("""
            () => {
                const articles = document.querySelectorAll('article');
                if (articles.length === 0) return '';
                const last = articles[articles.length - 1];
                return (last.innerText || '').trim();
            }
        """)
        if text:
            log.debug(f"Extracted via DOM (last article): {len(text)} chars")
            return text
    except Exception:
        pass

    log.error("Could not extract any assistant response")
    return ""


# Keep old name as alias for backward compat
extract_last_response = extract_last_response_via_copy
