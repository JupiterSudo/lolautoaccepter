"""
League of Legends queue auto-accept via screen matching.

Pipeline:
  - Multiscale template match on CLAHE grayscale (lighting invariance)
  - Multiscale match on Canny edges (shape; survives gamma/resampling)
  - Optional ORB keypoints when template correlation is weak (hybrid mode)

Run: python lol_auto_accept.py  (or use launch.bat)

Terms of Service: Automating the client may violate Riot's ToS. Use at your own risk.
"""

from __future__ import annotations

__version__ = "1.9"

import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
import paho.mqtt.client as mqtt
import cv2
import mss
import numpy as np
import pyautogui
import os
from dotenv import load_dotenv

# mss >= 10 renamed the class to MSS (mss.mss is deprecated); keep older versions working.
_MSS = getattr(mss, "MSS", None) or mss.mss

class MatchHit(NamedTuple):
    """Template match in capture coordinates (pixels relative to grabbed frame)."""

    center_x: int
    center_y: int
    confidence: float


def _windows_set_dpi_aware() -> None:
    """Prefer per-monitor DPI awareness so screen coords match physical pixels."""
    if sys.platform != "win32":
        return
    import ctypes

    for attempt in (
        lambda: ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)),
        lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2),
        lambda: ctypes.windll.user32.SetProcessDPIAware(),
    ):
        try:
            attempt()
            return
        except Exception:
            continue


_windows_set_dpi_aware()

# --- CONFIG (edit these) -------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATE = SCRIPT_DIR / "image.png"

# How to combine signals:
#   "hybrid" — best of gray+CLAHE and Canny edges (recommended)
#   "gray"   — CLAHE grayscale only
#   "edges"  — Canny edges only
DETECTOR = "hybrid"

# Minimum winning score (correlation-style, not “percent of image correct”).
THRESHOLD = 0.7

POLL_INTERVAL = 0.5
# Each wait = POLL_INTERVAL + random extra from 0 to POLL_JITTER, in POLL_JITTER_STEP increments.
POLL_JITTER = 1.0
POLL_JITTER_STEP = 0.05
USE_LEAGUE_WINDOW = False
REGION: dict[str, int] | None = None
DRY_RUN = False
CLICK_COOLDOWN = 4.0
# After an Accept click, close the script once this many seconds pass with no further click.
# Each new click resets the timer, so a re-pop (someone else declined) still gets accepted.
# 0 = never close.
EXIT_AFTER_LAST_ACCEPT = 300

# After an accept, OCR champ select once the mouse is idle (see ban_assist.py for its settings).
# Needs: pip install rapidocr onnxruntime. Tip: USE_LEAGUE_WINDOW = True makes OCR much faster
# than reading the whole multi-monitor desktop.
USE_BAN_ASSIST = True

# Home Assistant notification over MQTT when the Accept button is found.
# True = send it (needs MQTT_USERNAME / MQTT_PASSWORD in .env); False = skip it.
USE_MQTT = True

# Template match cost grows with pixels. Huge virtual desktops need a cap.
# 0 = full resolution (accurate but can be very slow).
MATCH_MAX_SCREEN_SIDE = 2560

MULTISCALE_MATCH = True
TEMPLATE_SCALES = (0.82, 0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12, 1.18)
USE_WIDE_TEMPLATE_SCALES = False
TEMPLATE_SCALES_WIDE = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.35, 1.6)

# ORB fallback: helps when pixel values differ but structure matches.
USE_ORB_FALLBACK = True
ORB_MAX_SCREEN_SIDE = 2560
ORB_MIN_GOOD_MATCHES = 12
ORB_N_FEATURES = 800
ORB_RATIO = 0.75
ORB_CONF_BASE = 0.45
ORB_CONF_PER_MATCH = 0.018

DEBUG_LOG_EACH_LOOP = True
LOG_CAPTURE_GEOMETRY = True
# -------------------------------------------------------------------------

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


def next_poll_interval() -> float:
    """POLL_INTERVAL plus a random 0..POLL_JITTER extra, snapped to POLL_JITTER_STEP."""
    steps = int(round(POLL_JITTER / POLL_JITTER_STEP)) if POLL_JITTER_STEP > 0 else 0
    return round(POLL_INTERVAL + random.randint(0, steps) * POLL_JITTER_STEP, 4)


def get_league_monitor_region() -> dict[str, int] | None:
    """Bounding box of a League/Riot client window, or None if pygetwindow is missing or no match."""
    try:
        import pygetwindow as gw
    except ImportError:
        return None

    title_keywords = ("league of legends", "riot client", "league client")
    for window in gw.getAllWindows():
        title = (window.title or "").lower()
        if not title:
            continue
        if any(keyword in title for keyword in title_keywords) and window.width > 200 and window.height > 200:
            return {
                "left": window.left,
                "top": window.top,
                "width": window.width,
                "height": window.height,
            }
    return None


def resolve_capture_mon(region: dict[str, int] | None) -> dict[str, int]:
    """MSS monitor dict: either the user region or virtual desktop (monitors[0])."""
    with _MSS() as screenshot:
        if region is not None:
            return dict(region)
        return dict(screenshot.monitors[0])


def log_screen_setup(region: dict[str, int] | None) -> None:
    """Print MSS monitor list and the rectangle we will capture."""
    if not LOG_CAPTURE_GEOMETRY:
        return
    with _MSS() as screenshot:
        print("mss monitors (index 0 = entire virtual desktop, all monitors combined):")
        for index, monitor in enumerate(screenshot.monitors):
            print(
                f"  [{index}] left={monitor['left']} top={monitor['top']} "
                f"width={monitor['width']} height={monitor['height']}"
            )
    capture = resolve_capture_mon(region)
    print(
        f"Using capture: width={capture['width']} height={capture['height']} "
        f"origin=({capture['left']}, {capture['top']}) screen coords"
    )


def grab_screen(region: dict[str, int] | None) -> tuple[np.ndarray, int, int]:
    """BGR frame, then top-left (x, y) in screen coordinates for click mapping."""
    with _MSS() as screenshot:
        monitor = region if region is not None else screenshot.monitors[0]
        offset_x = monitor["left"]
        offset_y = monitor["top"]
        bgra = np.array(screenshot.grab(monitor))
    bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    return bgr, offset_x, offset_y


def bgr_to_gray_clahe(bgr: np.ndarray) -> np.ndarray:
    """Grayscale with CLAHE when the image is large enough for 8×8 tiles."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        return gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    try:
        return clahe.apply(gray)
    except cv2.error:
        return gray


def bgr_to_edges(bgr: np.ndarray) -> np.ndarray:
    """Canny edges; safe on tiny crops (multiscale can produce very small templates)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if width < 1 or height < 1:
        return np.zeros((max(height, 1), max(width, 1)), dtype=np.uint8)
    try:
        if width >= 3 and height >= 3:
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        else:
            blurred = np.ascontiguousarray(gray)
        median = float(np.median(blurred))
        if not np.isfinite(median):
            median = 127.0
        low = int(max(0, 0.66 * median))
        high = int(min(255, 1.33 * median))
        if high <= low:
            high = min(255, low + 1)
        if blurred.shape[0] < 2 or blurred.shape[1] < 2:
            return np.zeros((height, width), dtype=np.uint8)
        return cv2.Canny(blurred, low, high)
    except cv2.error:
        return np.zeros((height, width), dtype=np.uint8)


def _is_featureless(template_1ch: np.ndarray) -> bool:
    """
    True when the template has (almost) no variation, e.g. an empty Canny map after heavy downscaling.
    TM_CCOEFF_NORMED is undefined there and OpenCV reports a bogus 1.0 against any flat screen area.
    """
    return float(template_1ch.std()) < 1.0


def multiscale_match_raw(
    screen_bgr: np.ndarray,
    template_bgr: np.ndarray,
    scales: tuple[float, ...],
    bgr_to_1ch: Callable[[np.ndarray], np.ndarray],
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    """Best TM_CCOEFF_NORMED peak across scales; center and score are in ``screen_bgr`` pixel space."""
    screen_1ch = bgr_to_1ch(screen_bgr)
    screen_h, screen_w = screen_1ch.shape[:2]
    template_h0, template_w0 = template_bgr.shape[:2]
    best_score = -1.0
    best_cx = best_cy = 0
    for scale in scales:
        template_w = max(1, int(round(template_w0 * scale * template_geom_scale)))
        template_h = max(1, int(round(template_h0 * scale * template_geom_scale)))
        if template_w > screen_w or template_h > screen_h:
            continue
        if template_w < 3 or template_h < 3:
            continue
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_template = cv2.resize(template_bgr, (template_w, template_h), interpolation=interpolation)
        try:
            template_1ch = bgr_to_1ch(resized_template)
        except cv2.error:
            continue
        if template_1ch.shape[0] > screen_h or template_1ch.shape[1] > screen_w:
            continue
        if _is_featureless(template_1ch):
            continue
        try:
            match_map = cv2.matchTemplate(screen_1ch, template_1ch, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(match_map)
        score = float(max_val)
        if score > best_score:
            best_score = score
            tw, th = template_1ch.shape[1], template_1ch.shape[0]
            best_cx = max_loc[0] + tw // 2
            best_cy = max_loc[1] + th // 2
    return best_cx, best_cy, best_score


def single_scale_match_raw(
    screen_bgr: np.ndarray,
    template_bgr: np.ndarray,
    bgr_to_1ch: Callable[[np.ndarray], np.ndarray],
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    """Single-scale template match; same coordinate space as ``multiscale_match_raw``."""
    template_w0, template_h0 = template_bgr.shape[1], template_bgr.shape[0]
    template_w = max(1, int(round(template_w0 * template_geom_scale)))
    template_h = max(1, int(round(template_h0 * template_geom_scale)))
    interpolation = cv2.INTER_AREA if template_geom_scale < 1.0 else cv2.INTER_LINEAR
    if template_w < 3 or template_h < 3:
        return 0, 0, -1.0
    resized = cv2.resize(template_bgr, (template_w, template_h), interpolation=interpolation)
    screen_1ch = bgr_to_1ch(screen_bgr)
    try:
        template_1ch = bgr_to_1ch(resized)
    except cv2.error:
        return 0, 0, -1.0
    screen_h, screen_w = screen_1ch.shape[:2]
    th, tw = template_1ch.shape[:2]
    if th > screen_h or tw > screen_w:
        return 0, 0, -1.0
    if _is_featureless(template_1ch):
        return 0, 0, -1.0
    try:
        match_map = cv2.matchTemplate(screen_1ch, template_1ch, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return 0, 0, -1.0
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(match_map)
    center_x = max_loc[0] + tw // 2
    center_y = max_loc[1] + th // 2
    return center_x, center_y, float(max_val)


def orb_match_raw(
    screen_bgr: np.ndarray,
    template_bgr: np.ndarray,
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    """
    ORB features + Lowe ratio test; median of matched screen points as click target.
    Coordinates match ``screen_bgr`` (e.g. downscaled work image); caller maps to full frame.
    """
    height, width = screen_bgr.shape[:2]
    max_side = max(height, width, 1)
    downscale = min(1.0, ORB_MAX_SCREEN_SIDE / max_side)
    if downscale < 1.0:
        work_screen = cv2.resize(
            screen_bgr,
            (max(1, int(width * downscale)), max(1, int(height * downscale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work_screen = screen_bgr
        downscale = 1.0

    screen_gray = cv2.cvtColor(work_screen, cv2.COLOR_BGR2GRAY)
    if template_geom_scale != 1.0:
        small_w = max(1, int(round(template_bgr.shape[1] * template_geom_scale)))
        small_h = max(1, int(round(template_bgr.shape[0] * template_geom_scale)))
        template_small = cv2.resize(
            template_bgr,
            (small_w, small_h),
            interpolation=cv2.INTER_AREA if template_geom_scale < 1.0 else cv2.INTER_LINEAR,
        )
        template_gray = cv2.cvtColor(template_small, cv2.COLOR_BGR2GRAY)
    else:
        template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES)
    keypoints_template, descriptors_template = orb.detectAndCompute(template_gray, None)
    keypoints_screen, descriptors_screen = orb.detectAndCompute(screen_gray, None)
    if descriptors_template is None or descriptors_screen is None or len(keypoints_template) < 4:
        return 0, 0, -1.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(descriptors_template, descriptors_screen, k=2)
    good_matches: list[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue
        first, second = pair[0], pair[1]
        if first.distance < ORB_RATIO * second.distance:
            good_matches.append(first)

    if len(good_matches) < ORB_MIN_GOOD_MATCHES:
        return 0, 0, min(0.99, len(good_matches) / 40.0)

    screen_points = np.array([keypoints_screen[m.trainIdx].pt for m in good_matches], dtype=np.float64)
    median_x = float(np.median(screen_points[:, 0]))
    median_y = float(np.median(screen_points[:, 1]))
    center_x = int(round(median_x / downscale))
    center_y = int(round(median_y / downscale))
    confidence = min(1.0, ORB_CONF_BASE + len(good_matches) * ORB_CONF_PER_MATCH)
    return center_x, center_y, confidence


def run_detection(
    screen_bgr: np.ndarray,
    template_bgr: np.ndarray,
    threshold: float,
    scales: tuple[float, ...],
    multiscale: bool,
) -> tuple[MatchHit | None, float, str]:
    """
    Run the configured detector on ``screen_bgr``.

    Returns ``(hit_or_none, best_score, debug_line)``. Hit coordinates are in full capture resolution.
    """
    full_h, full_w = screen_bgr.shape[:2]
    work_bgr = screen_bgr
    scale_to_full_x = scale_to_full_y = 1.0
    # When the work image is downscaled, shrink the template by the same ratio (nw/full_w).
    template_geom_scale = 1.0

    if MATCH_MAX_SCREEN_SIDE > 0:
        longest = max(full_w, full_h)
        if longest > MATCH_MAX_SCREEN_SIDE:
            downscale_factor = MATCH_MAX_SCREEN_SIDE / longest
            new_w = max(1, int(round(full_w * downscale_factor)))
            new_h = max(1, int(round(full_h * downscale_factor)))
            work_bgr = cv2.resize(screen_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_to_full_x = full_w / new_w
            scale_to_full_y = full_h / new_h
            template_geom_scale = new_w / full_w

    def match_gray() -> tuple[int, int, float]:
        if multiscale:
            return multiscale_match_raw(work_bgr, template_bgr, scales, bgr_to_gray_clahe, template_geom_scale)
        return single_scale_match_raw(work_bgr, template_bgr, bgr_to_gray_clahe, template_geom_scale)

    def match_edges() -> tuple[int, int, float]:
        if multiscale:
            return multiscale_match_raw(work_bgr, template_bgr, scales, bgr_to_edges, template_geom_scale)
        return single_scale_match_raw(work_bgr, template_bgr, bgr_to_edges, template_geom_scale)

    mode = DETECTOR.lower()
    gray_cx, gray_cy, gray_score = 0, 0, -1.0
    edge_cx, edge_cy, edge_score = 0, 0, -1.0

    if mode == "gray":
        gray_cx, gray_cy, gray_score = match_gray()
        best_cx, best_cy, best_score = gray_cx, gray_cy, gray_score
        source_tag = "gray+clahe"
        detail = f"gray={gray_score:.3f}"
    elif mode == "edges":
        edge_cx, edge_cy, edge_score = match_edges()
        best_cx, best_cy, best_score = edge_cx, edge_cy, edge_score
        source_tag = "edges"
        detail = f"edges={edge_score:.3f}"
    else:
        gray_cx, gray_cy, gray_score = match_gray()
        edge_cx, edge_cy, edge_score = match_edges()
        if edge_score > gray_score:
            best_cx, best_cy, best_score, source_tag = edge_cx, edge_cy, edge_score, "edges"
        else:
            best_cx, best_cy, best_score, source_tag = gray_cx, gray_cy, gray_score, "gray+clahe"
        detail = f"gray={gray_score:.3f} edges={edge_score:.3f}"

    if USE_ORB_FALLBACK and mode == "hybrid":
        orb_cx, orb_cy, orb_score = orb_match_raw(work_bgr, template_bgr, template_geom_scale)
        if orb_score > best_score:
            best_cx, best_cy, best_score, source_tag = orb_cx, orb_cy, orb_score, "orb"
        detail += f" orb={orb_score:.3f}"

    best_cx = int(round(best_cx * scale_to_full_x))
    best_cy = int(round(best_cy * scale_to_full_y))

    detail = f"{source_tag} | {detail}"
    if template_geom_scale < 1.0:
        detail += f" | match_res={work_bgr.shape[1]}×{work_bgr.shape[0]}"

    if best_score < threshold:
        return None, best_score, detail
    return MatchHit(center_x=best_cx, center_y=best_cy, confidence=best_score), best_score, detail

MQTT_HOST = "192.168.0.240"
MQTT_PORT = 1883
MQTT_TOPIC = "homeassistant/lol_auto_accept/state"

load_dotenv(SCRIPT_DIR / ".env")
user = os.environ.get("MQTT_USERNAME")
password = os.environ.get("MQTT_PASSWORD")
if USE_MQTT and not (user and password):
    print(
        f"MQTT disabled: MQTT_USERNAME / MQTT_PASSWORD not set (add them to {SCRIPT_DIR / '.env'}).",
        file=sys.stderr,
    )
    USE_MQTT = False


def notifyViaHA() -> None:
    """Publish to Home Assistant; failures are logged, never fatal to the accept loop."""
    if not USE_MQTT:
        return
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set(user, password)
    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=10)
        client.loop_start()
        client.publish(MQTT_TOPIC, "activate").wait_for_publish(timeout=2.0)
    except Exception as exc:
        print(f"MQTT notify failed ({MQTT_HOST}:{MQTT_PORT}): {exc}", file=sys.stderr)
    finally:
        # Always stop the network thread, even when connect/publish failed.
        client.disconnect()
        client.loop_stop()


def main() -> int:
    template_path = TEMPLATE
    if not template_path.is_file():
        print(f"Template not found: {template_path}", file=sys.stderr)
        return 1

    template_bgr = cv2.imdecode(np.fromfile(str(template_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if template_bgr is None:
        print(f"Could not read image: {template_path}", file=sys.stderr)
        return 1

    template_w, template_h = int(template_bgr.shape[1]), int(template_bgr.shape[0])
    print(
        f"Template pixels (W×H): {template_w}×{template_h} | DETECTOR={DETECTOR} | multiscale={MULTISCALE_MATCH} "
        f"| MATCH_MAX_SCREEN_SIDE={MATCH_MAX_SCREEN_SIDE} (0=full res, slow)"
    )
    print(
        "Scores are correlation / learned confidence, not percent of pixels correct. "
        "Hybrid uses shape (edges) so the same graphic can score higher than raw gray."
    )

    capture_region = REGION
    if capture_region is None and USE_LEAGUE_WINDOW:
        capture_region = get_league_monitor_region()
        if capture_region:
            print(f"Using client window region: {capture_region}")
        else:
            print("League/Riot window not found; searching full desktop.", file=sys.stderr)

    log_screen_setup(capture_region)

    print(f"lol_auto_accept v{__version__}. Running. Corner failsafe on. Ctrl+C to exit.")
    if capture_region is not None:
        print(f"Search region: {capture_region}")
    else:
        print("Search area: mss.monitors[0] (full virtual desktop).")
    print(
        f"threshold={THRESHOLD} interval={POLL_INTERVAL}s+0-{POLL_JITTER}s (step {POLL_JITTER_STEP}s) ORB={USE_ORB_FALLBACK} MQTT={USE_MQTT} "
        f"| template={template_path}"
    )

    scales: tuple[float, ...] = TEMPLATE_SCALES
    if USE_WIDE_TEMPLATE_SCALES:
        scales = tuple(sorted(set(TEMPLATE_SCALES + TEMPLATE_SCALES_WIDE)))

    ban_assist = None
    if USE_BAN_ASSIST:
        from ban_assist import BanAssist

        try:
            ban_assist = BanAssist(grab=lambda: grab_screen(capture_region))
        except OSError as exc:  # input hooks unavailable: run as a plain auto-accepter
            print(f"Ban assist disabled: {exc}", file=sys.stderr)

    last_click_time = 0.0
    has_clicked = False
    try:
        while True:
            screen_bgr, screen_offset_x, screen_offset_y = grab_screen(capture_region)
            hit, best_score, debug_detail = run_detection(
                screen_bgr, template_bgr, THRESHOLD, scales, MULTISCALE_MATCH
            )
            now = time.monotonic()
            if DEBUG_LOG_EACH_LOOP:
                print(f"[debug] best={best_score:.3f} (need {THRESHOLD}) — {debug_detail}")
            if hit:
                click_x = screen_offset_x + hit.center_x
                click_y = screen_offset_y + hit.center_y
                if now - last_click_time < CLICK_COOLDOWN:
                    time.sleep(next_poll_interval())
                    continue
                print(f"Match conf={hit.confidence:.3f} -> click ({click_x}, {click_y}) [{debug_detail}]")
                if not DRY_RUN:
                    pyautogui.click(click_x, click_y)
                last_click_time = now
                if ban_assist is not None:
                    ban_assist.arm()
                notifyViaHA()
                has_clicked = True
                if EXIT_AFTER_LAST_ACCEPT > 0:
                    print(f"Accepted. Will close in {EXIT_AFTER_LAST_ACCEPT}s unless it pops again.")
            elif (
                has_clicked
                and EXIT_AFTER_LAST_ACCEPT > 0
                and now - last_click_time >= EXIT_AFTER_LAST_ACCEPT
                and not (ban_assist is not None and ban_assist.active)
            ):
                print(f"No pop-up for {EXIT_AFTER_LAST_ACCEPT}s since last accept. Exiting.")
                return 0
            time.sleep(next_poll_interval())
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    finally:
        if ban_assist is not None:
            ban_assist.stop()


if __name__ == "__main__":
    raise SystemExit(main())
