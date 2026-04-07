"""
Image handler — detects, extracts, and downloads generated images.

When ChatGPT generates an image via DALL-E, the response contains:
- An <img> tag with the image URL (hosted on openai.com)
- A "Image created" text indicator
- An image title/alt text (description of what was generated)

This module:
1. Detects if the last assistant message contains generated images
2. Extracts image URLs and metadata
3. Downloads images to local disk
4. Returns ImageInfo objects with URLs and local paths
"""

from __future__ import annotations

import hashlib
import re
import time

from patchright.async_api import Page

from src.config import Config
from src.selectors import Selectors
from src.chatgpt.models import ImageInfo
from src.log import setup_logging

log = setup_logging("image_handler")


async def _detect_visual_turn_metadata(page: Page) -> dict[str, object] | None:
    """
    Detect a recent turn that likely contains generated-image UI even when
    raw image URLs are not directly extractable.
    """
    return await page.evaluate("""
        () => {
            const turns = [...document.querySelectorAll('article, .agent-turn')];
            if (turns.length === 0) return null;

            const recent = turns.slice(-3);
            const agentTurns = [...document.querySelectorAll('.agent-turn')];
            const articles = [...document.querySelectorAll('article')];

            for (let idx = recent.length - 1; idx >= 0; idx--) {
                const turn = recent[idx];
                const text = (turn.innerText || '').trim();
                const hasChoiceText =
                    /Which image do you like more\\?/i.test(text) ||
                    /Image 1 is better/i.test(text) ||
                    /Image 2 is better/i.test(text);
                const hasLargeVisual =
                    [...turn.querySelectorAll('img, canvas, svg, [style*="background-image"]')]
                        .some((node) => {
                            const rect = node.getBoundingClientRect();
                            return rect.width >= 180 && rect.height >= 180;
                        });
                if (!hasChoiceText && !hasLargeVisual) {
                    continue;
                }

                const parts = text
                    .split(/\\n+/)
                    .map((part) => part.trim())
                    .filter(Boolean)
                    .filter((part) => !/^skip$/i.test(part))
                    .filter((part) => !/^image [12] is better$/i.test(part));
                const title = parts.find((part) => !/^Which image do you like more\\??$/i.test(part)) || "";
                const meta = { title, text };
                if (turn.classList?.contains('agent-turn')) {
                    return {
                        ...meta,
                        turnType: 'agent-turn',
                        turnIndex: agentTurns.indexOf(turn),
                    };
                }

                return {
                    ...meta,
                    turnType: 'article',
                    turnIndex: articles.indexOf(turn),
                };
            }
            return null;
        }
    """)


async def capture_visual_turn_screenshot(
    page: Page,
    *,
    turn_type: str,
    turn_index: int,
    filename_hint: str = "",
) -> str:
    """
    Capture the conversation turn as a screenshot when ChatGPT exposes generated
    images in a comparison layout instead of stable downloadable image URLs.
    """
    Config.ensure_dirs()

    safe_name = re.sub(r"[^\w\s-]", "", filename_hint or "generated_visual_turn")[:60].strip()
    safe_name = re.sub(r"\s+", "_", safe_name) or "generated_visual_turn"
    ts = int(time.time())
    local_path = Config.IMAGES_DIR / f"{safe_name}_{ts}.png"

    if turn_type == "agent-turn":
        locator = page.locator(".agent-turn").nth(turn_index)
    else:
        locator = page.locator("article").nth(turn_index)
    await locator.screenshot(path=str(local_path))
    log.info(f"Captured visual turn screenshot: {local_path}")
    return str(local_path)


async def detect_images_in_response(page: Page) -> list[dict]:
    """
    Check the last conversation turn for generated images.

    ChatGPT DALL-E image responses do NOT use data-message-author-role.
    Instead, images appear inside an article turn with:
    - img[alt="Generated image"]
    - div[id^="image-"] containers
    - src from chatgpt.com/backend-api/estuary/content

    Returns a list of dicts: [{url, alt, title}, ...] or empty list.
    """
    result = await page.evaluate("""
        () => {
            const turns = [...document.querySelectorAll('article, .agent-turn')];
            if (turns.length === 0) return [];

            const candidateTurns = turns.slice(-3).reverse();

            const parseBackgroundImage = (value) => {
                const match = /url\\((['"]?)(.*?)\\1\\)/.exec(value || '');
                return match ? (match[2] || '').trim() : '';
            };

            const looksLikeGeneratedImage = (url, width, height, alt, cls) => {
                const lowerUrl = (url || '').toLowerCase();
                const lowerAlt = (alt || '').toLowerCase();
                const lowerCls = (cls || '').toLowerCase();
                if (!lowerUrl) return false;
                if (lowerAlt.includes('avatar') || lowerCls.includes('avatar')) return false;
                if (width < 160 || height < 160) return false;
                return (
                    lowerUrl.startsWith('blob:') ||
                    lowerUrl.startsWith('data:image/') ||
                    lowerUrl.includes('backend-api/estuary') ||
                    lowerUrl.includes('oaiusercontent.com') ||
                    lowerUrl.includes('openai.com') ||
                    lowerUrl.includes('chatgpt.com') ||
                    lowerAlt.includes('generated image') ||
                    lowerAlt.includes('image')
                );
            };

            const extractTitle = (turn) => {
                const candidates = [];
                for (const btn of turn.querySelectorAll('button')) {
                    const text = (btn.innerText || '').trim();
                    if (text) candidates.push(text);
                }
                for (const span of turn.querySelectorAll('span, div, p')) {
                    const text = (span.innerText || '').trim();
                    if (text) candidates.push(text);
                }
                for (const text of candidates) {
                    if (text.includes('•')) {
                        const bulletIdx = text.indexOf('•');
                        const suffix = text.substring(bulletIdx + 1).trim();
                        if (suffix) return suffix;
                    }
                    if (
                        text.length > 5 &&
                        text.length < 200 &&
                        !/^chatgpt said:?$/i.test(text) &&
                        !/^which image do you like more\\??$/i.test(text) &&
                        !/^image [12] is better$/i.test(text) &&
                        !/^skip$/i.test(text) &&
                        !/^edit$/i.test(text) &&
                        !/^copy response$/i.test(text) &&
                        !/^like this image$/i.test(text) &&
                        !/^dislike this image$/i.test(text) &&
                        !/^share this image$/i.test(text) &&
                        !/^more actions$/i.test(text)
                    ) {
                        return text;
                    }
                }
                return '';
            };

            for (const turn of candidateTurns) {
                const title = extractTitle(turn);
                const nodes = [
                    ...turn.querySelectorAll('img, picture img, [role="button"] img, button img'),
                ];
                const results = [];
                const seen = new Set();

                for (const img of nodes) {
                    const rect = img.getBoundingClientRect();
                    const width = Math.max(
                        rect.width || 0,
                        img.naturalWidth || 0,
                        img.width || 0
                    );
                    const height = Math.max(
                        rect.height || 0,
                        img.naturalHeight || 0,
                        img.height || 0
                    );
                    const src = (
                        img.currentSrc ||
                        img.src ||
                        img.getAttribute('src') ||
                        img.getAttribute('data-src') ||
                        ''
                    ).trim();
                    const alt = (img.alt || img.getAttribute('aria-label') || '').trim();
                    const cls = img.className || '';

                    if (!looksLikeGeneratedImage(src, width, height, alt, cls)) {
                        continue;
                    }
                    if (seen.has(src)) continue;
                    seen.add(src);
                    const cleanedAlt = alt.replace(/^Generated image:\s*/i, '').trim();
                    results.push({
                        url: src,
                        alt,
                        title: title || cleanedAlt,
                        width,
                        height
                    });
                }

                if (results.length === 0) {
                    const bgNodes = turn.querySelectorAll('[style*="background-image"]');
                    for (const node of bgNodes) {
                        const rect = node.getBoundingClientRect();
                        const width = rect.width || 0;
                        const height = rect.height || 0;
                        const src = parseBackgroundImage(node.style.backgroundImage || '');
                        if (!looksLikeGeneratedImage(src, width, height, '', node.className || '')) {
                            continue;
                        }
                        if (seen.has(src)) continue;
                        seen.add(src);
                        results.push({ url: src, alt: '', title, width, height });
                    }
                }

                if (results.length > 0) {
                    return results.map(({ url, alt, title }) => ({ url, alt, title }));
                }
            }

            return [];
        }
    """)

    if result:
        log.info(f"Detected {len(result)} generated image(s) in response")
        for i, img in enumerate(result):
            log.debug(f"  Image {i+1}: alt='{img.get('alt', '')[:50]}', url={img.get('url', '')[:80]}...")
    else:
        log.debug("No generated images detected in response")

    return result or []


async def download_image(page: Page, url: str, filename_hint: str = "") -> str:
    """
    Download an image from a URL using the browser's fetch API.

    Uses the browser context so cookies/auth are preserved (required
    for OpenAI-hosted images that may need authentication).

    Returns the local file path.
    """
    Config.ensure_dirs()

    # Generate a filename from the URL or hint
    if filename_hint:
        # Clean the hint for use as filename
        safe_name = re.sub(r'[^\w\s-]', '', filename_hint)[:60].strip()
        safe_name = re.sub(r'\s+', '_', safe_name)
    else:
        # Use hash of URL as filename
        safe_name = hashlib.md5(url.encode()).hexdigest()[:12]

    # Add timestamp to avoid collisions
    ts = int(time.time())
    filename = f"{safe_name}_{ts}.png"
    local_path = Config.IMAGES_DIR / filename

    log.info(f"Downloading image to {local_path}...")

    try:
        # Use browser's fetch to download (preserves auth cookies)
        image_data = await page.evaluate("""
            async (url) => {
                try {
                    const response = await fetch(url);
                    if (!response.ok) return null;
                    const blob = await response.blob();
                    const reader = new FileReader();
                    return new Promise((resolve) => {
                        reader.onloadend = () => resolve(reader.result);
                        reader.readAsDataURL(blob);
                    });
                } catch (e) {
                    return null;
                }
            }
        """, url)

        if image_data and image_data.startswith("data:"):
            # Strip the data URL prefix to get raw base64
            import base64
            header, b64data = image_data.split(",", 1)

            # Detect actual format from MIME type
            if "png" in header:
                ext = ".png"
            elif "jpeg" in header or "jpg" in header:
                ext = ".jpg"
            elif "webp" in header:
                ext = ".webp"
            else:
                ext = ".png"

            # Update filename with correct extension
            filename = f"{safe_name}_{ts}{ext}"
            local_path = Config.IMAGES_DIR / filename

            raw_bytes = base64.b64decode(b64data)
            local_path.write_bytes(raw_bytes)

            size_kb = len(raw_bytes) / 1024
            log.info(f"Image saved: {local_path} ({size_kb:.1f} KB)")
            return str(local_path)

        else:
            log.warning("Failed to fetch image data via browser")

    except Exception as e:
        log.error(f"Image download failed: {e}", exc_info=True)

    # Fallback: try using the page to download via navigation
    # (less reliable but works for some cases)
    try:
        import urllib.request
        urllib.request.urlretrieve(url, str(local_path))
        log.info(f"Image saved via urllib: {local_path}")
        return str(local_path)
    except Exception as e2:
        log.error(f"Fallback download also failed: {e2}")

    return ""


async def extract_images_from_response(page: Page) -> list[ImageInfo]:
    """
    Full pipeline: detect images in the last response, download them,
    and return ImageInfo objects with both URLs and local paths.
    """
    raw_images = await detect_images_in_response(page)
    image_infos = []
    for img_data in raw_images:
        url = img_data.get("url", "")
        alt = img_data.get("alt", "")
        title = img_data.get("title", "")

        # Download the image
        hint = alt or title or "chatgpt_image"
        local_path = await download_image(page, url, filename_hint=hint)

        image_infos.append(ImageInfo(
            url=url,
            alt=alt,
            local_path=local_path,
            prompt_title=title,
        ))

    if image_infos:
        log.info(f"Processed {len(image_infos)} image(s)")
        return image_infos

    visual_turn = await _detect_visual_turn_metadata(page)
    if not isinstance(visual_turn, dict):
        return []

    turn_type = str(visual_turn.get("turnType") or "").strip()
    turn_index = int(visual_turn.get("turnIndex") or -1)
    if turn_type not in {"article", "agent-turn"} or turn_index < 0:
        return []

    title = str(visual_turn.get("title") or "").strip()
    text = str(visual_turn.get("text") or "").strip()
    hint = title or "generated_visual_turn"
    try:
        screenshot_path = await capture_visual_turn_screenshot(
            page,
            turn_type=turn_type,
            turn_index=turn_index,
            filename_hint=hint,
        )
    except Exception as exc:
        log.error(f"Visual turn screenshot failed: {exc}", exc_info=True)
        return []

    log.info("Processed 1 visual-turn screenshot image")
    return [
        ImageInfo(
            url="",
            alt="Generated image comparison",
            local_path=screenshot_path,
            prompt_title=title or text,
        )
    ]
