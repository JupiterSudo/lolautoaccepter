"""
League of Legends queue auto-accept via screen matching.

Uses a stronger stack than plain grayscale template match:
  - Multiscale template match on CLAHE grayscale (lighting)
  - Multiscale match on Canny edges (shape; survives gamma/viewer resampling better)
  - Optional ORB keypoints when template correlation is weak

Run: python lol_auto_accept.py  (or use launch.bat)

Terms of Service: Automating the client may violate Riot's ToS. Use at your own risk.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import mss
import numpy as np
import pyautogui

Hit = tuple[int, int, float]  # center_x in capture, center_y in capture, confidence


def _windows_set_dpi_aware() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


_windows_set_dpi_aware()

# --- CONFIG (edit these) -------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATE = SCRIPT_DIR / "image.png"

# How to combine signals:
#   "hybrid" — best of gray+CLAHE and Canny edges (recommended)
#   "gray"   — CLAHE grayscale only (old behavior, slightly tuned)
#   "edges"  — Canny edges only
DETECTOR = "hybrid"

# One threshold for the winning score (still not "percent of image"; see module doc).
THRESHOLD = 0.7

POLL_INTERVAL = 0.5
USE_LEAGUE_WINDOW = False
REGION: dict[str, int] | None = None
DRY_RUN = False
CLICK_COOLDOWN = 4.0

# Template match is O(screen_pixels). Huge virtual desktops (e.g. triple 4K) are
# brutally slow without this. 0 = match full resolution (accurate but very slow).
MATCH_MAX_SCREEN_SIDE = 2560

MULTISCALE_MATCH = True
TEMPLATE_SCALES = (0.82, 0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12, 1.18)
USE_WIDE_TEMPLATE_SCALES = False
TEMPLATE_SCALES_WIDE = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.35, 1.6)

# Extra ORB pass: helps when pixel values differ but structure matches (viewer/client).
USE_ORB_FALLBACK = True
ORB_MAX_SCREEN_SIDE = 2560  # downscale big desktops for ORB speed
ORB_MIN_GOOD_MATCHES = 12
ORB_N_FEATURES = 800
ORB_RATIO = 0.75
# Map match count → pseudo-confidence comparable-ish to template scores
ORB_CONF_BASE = 0.45
ORB_CONF_PER_MATCH = 0.018

# If True, print best confidence and detail every poll (every loop iteration).
DEBUG_LOG_EACH_LOOP = True
LOG_CAPTURE_GEOMETRY = True
# -------------------------------------------------------------------------

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


def get_league_monitor_region() -> dict[str, int] | None:
    try:
        import pygetwindow as gw
    except ImportError:
        return None

    keywords = ("league of legends", "riot client", "league client")
    for w in gw.getAllWindows():
        title = (w.title or "").lower()
        if not title:
            continue
        if any(k in title for k in keywords) and w.width > 200 and w.height > 200:
            return {
                "left": w.left,
                "top": w.top,
                "width": w.width,
                "height": w.height,
            }
    return None


def resolve_capture_mon(region: dict[str, int] | None) -> dict:
    with mss.mss() as sct:
        if region is not None:
            return dict(region)
        return dict(sct.monitors[0])


def log_screen_setup(region: dict[str, int] | None) -> None:
    if not LOG_CAPTURE_GEOMETRY:
        return
    with mss.mss() as sct:
        print("mss monitors (index 0 = entire virtual desktop, all monitors combined):")
        for i, m in enumerate(sct.monitors):
            print(
                f"  [{i}] left={m['left']} top={m['top']} "
                f"width={m['width']} height={m['height']}"
            )
    mon = resolve_capture_mon(region)
    print(
        f"Using capture: width={mon['width']} height={mon['height']} "
        f"origin=({mon['left']}, {mon['top']}) screen coords"
    )


def grab_screen(region: dict[str, int] | None) -> tuple[np.ndarray, int, int]:
    with mss.mss() as sct:
        if region is not None:
            mon = region
        else:
            mon = sct.monitors[0]
        off_x, off_y = mon["left"], mon["top"]
        shot = np.array(sct.grab(mon))
    bgr = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
    return bgr, off_x, off_y


def bgr_to_gray_clahe(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    # CLAHE tile (8,8) is invalid / unstable when the image is smaller than the tile.
    if h < 8 or w < 8:
        return g
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    try:
        return clahe.apply(g)
    except cv2.error:
        return g


def bgr_to_edges(bgr: np.ndarray) -> np.ndarray:
    """Canny edges; safe on tiny crops (multiscale can produce 1×1–2×2 templates)."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    if w < 1 or h < 1:
        return np.zeros((max(h, 1), max(w, 1)), dtype=np.uint8)
    try:
        # GaussianBlur(3×3) throws on some OpenCV builds when w or h < 3.
        if w >= 3 and h >= 3:
            blurred = cv2.GaussianBlur(g, (3, 3), 0)
        else:
            blurred = np.ascontiguousarray(g)
        med = float(np.median(blurred))
        if not np.isfinite(med):
            med = 127.0
        lo = int(max(0, 0.66 * med))
        hi = int(min(255, 1.33 * med))
        if hi <= lo:
            hi = min(255, lo + 1)
        if blurred.shape[0] < 2 or blurred.shape[1] < 2:
            return np.zeros((h, w), dtype=np.uint8)
        return cv2.Canny(blurred, lo, hi)
    except cv2.error:
        return np.zeros((h, w), dtype=np.uint8)


def multiscale_match_raw(
    screen_bgr: np.ndarray,
    templ_bgr: np.ndarray,
    scales: tuple[float, ...],
    bgr_to_1ch: Callable[[np.ndarray], np.ndarray],
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    """Best TM_CCOEFF_NORMED peak across scales; returns center + score in screen_bgr pixels."""
    screen_1 = bgr_to_1ch(screen_bgr)
    sh, sw = screen_1.shape[:2]
    th0, tw0 = templ_bgr.shape[:2]
    best_val = -1.0
    best_cx, best_cy = 0, 0
    for s in scales:
        tw = max(1, int(round(tw0 * s * template_geom_scale)))
        th = max(1, int(round(th0 * s * template_geom_scale)))
        if tw > sw or th > sh:
            continue
        # Skip degenerate sizes that still crash OpenCV ops in edge/CLAHE paths.
        if tw < 3 or th < 3:
            continue
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        r = cv2.resize(templ_bgr, (tw, th), interpolation=interp)
        try:
            tpl_1 = bgr_to_1ch(r)
        except cv2.error:
            continue
        if tpl_1.shape[0] > sh or tpl_1.shape[1] > sw:
            continue
        try:
            res = cv2.matchTemplate(screen_1, tpl_1, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        _min_v, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
        v = float(max_val)
        if v > best_val:
            best_val = v
            twp, thp = tpl_1.shape[1], tpl_1.shape[0]
            best_cx = max_loc[0] + twp // 2
            best_cy = max_loc[1] + thp // 2
    return best_cx, best_cy, best_val


def single_scale_match_raw(
    screen_bgr: np.ndarray,
    templ_bgr: np.ndarray,
    bgr_to_1ch: Callable[[np.ndarray], np.ndarray],
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    tw0, th0 = templ_bgr.shape[1], templ_bgr.shape[0]
    tw = max(1, int(round(tw0 * template_geom_scale)))
    th = max(1, int(round(th0 * template_geom_scale)))
    interp = cv2.INTER_AREA if template_geom_scale < 1.0 else cv2.INTER_LINEAR
    if tw < 3 or th < 3:
        return 0, 0, -1.0
    r = cv2.resize(templ_bgr, (tw, th), interpolation=interp)
    screen_1 = bgr_to_1ch(screen_bgr)
    try:
        tpl_1 = bgr_to_1ch(r)
    except cv2.error:
        return 0, 0, -1.0
    sh, sw = screen_1.shape[:2]
    th, tw = tpl_1.shape[:2]
    if th > sh or tw > sw:
        return 0, 0, -1.0
    try:
        res = cv2.matchTemplate(screen_1, tpl_1, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return 0, 0, -1.0
    _min_v, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
    v = float(max_val)
    cx = max_loc[0] + tw // 2
    cy = max_loc[1] + th // 2
    return cx, cy, v


def orb_match_raw(
    screen_bgr: np.ndarray,
    templ_bgr: np.ndarray,
    template_geom_scale: float = 1.0,
) -> tuple[int, int, float]:
    """
    ORB + Lowe ratio; median of matched screen points as click target.
    Coordinates are in the same space as screen_bgr (e.g. downscaled work image).
    """
    h, w = screen_bgr.shape[:2]
    mside = max(h, w, 1)
    scale = min(1.0, ORB_MAX_SCREEN_SIDE / mside)
    if scale < 1.0:
        scr = cv2.resize(
            screen_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scr = screen_bgr
        scale = 1.0

    sg = cv2.cvtColor(scr, cv2.COLOR_BGR2GRAY)
    if template_geom_scale != 1.0:
        ttw = max(1, int(round(templ_bgr.shape[1] * template_geom_scale)))
        tth = max(1, int(round(templ_bgr.shape[0] * template_geom_scale)))
        tsmall = cv2.resize(
            templ_bgr,
            (ttw, tth),
            interpolation=cv2.INTER_AREA if template_geom_scale < 1.0 else cv2.INTER_LINEAR,
        )
        tg = cv2.cvtColor(tsmall, cv2.COLOR_BGR2GRAY)
    else:
        tg = cv2.cvtColor(templ_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES)
    k1, d1 = orb.detectAndCompute(tg, None)
    k2, d2 = orb.detectAndCompute(sg, None)
    if d1 is None or d2 is None or len(k1) < 4:
        return 0, 0, -1.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(d1, d2, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ORB_RATIO * n.distance:
            good.append(m)

    if len(good) < ORB_MIN_GOOD_MATCHES:
        return 0, 0, min(0.99, len(good) / 40.0)

    pts = np.array([k2[m.trainIdx].pt for m in good], dtype=np.float64)
    cx_s = float(np.median(pts[:, 0]))
    cy_s = float(np.median(pts[:, 1]))
    cx = int(round(cx_s / scale))
    cy = int(round(cy_s / scale))
    conf = min(1.0, ORB_CONF_BASE + len(good) * ORB_CONF_PER_MATCH)
    return cx, cy, conf


def run_detection(
    screen_bgr: np.ndarray,
    templ_bgr: np.ndarray,
    threshold: float,
    scales: tuple[float, ...],
    multiscale: bool,
) -> tuple[Hit | None, float, str]:
    """
    Returns (hit or None, best_score, debug_detail).
    Click coordinates are mapped back to full capture resolution.
    """
    hf, wf = screen_bgr.shape[:2]
    work = screen_bgr
    map_x = map_y = 1.0
    geom = 1.0
    if MATCH_MAX_SCREEN_SIDE > 0:
        m = max(wf, hf)
        if m > MATCH_MAX_SCREEN_SIDE:
            f = MATCH_MAX_SCREEN_SIDE / m
            nw = max(1, int(round(wf * f)))
            nh = max(1, int(round(hf * f)))
            work = cv2.resize(screen_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            map_x = wf / nw
            map_y = hf / nh
            geom = nw / wf

    gs = es = -1.0
    gx = gy = ex = ey = 0

    def run_gray() -> tuple[int, int, float]:
        if multiscale:
            return multiscale_match_raw(work, templ_bgr, scales, bgr_to_gray_clahe, geom)
        return single_scale_match_raw(work, templ_bgr, bgr_to_gray_clahe, geom)

    def run_edges() -> tuple[int, int, float]:
        if multiscale:
            return multiscale_match_raw(work, templ_bgr, scales, bgr_to_edges, geom)
        return single_scale_match_raw(work, templ_bgr, bgr_to_edges, geom)

    det = DETECTOR.lower()
    if det == "gray":
        gx, gy, gs = run_gray()
        cx, cy, sc = gx, gy, gs
        tag = "gray+clahe"
        detail = f"gray={gs:.3f}"
    elif det == "edges":
        ex, ey, es = run_edges()
        cx, cy, sc = ex, ey, es
        tag = "edges"
        detail = f"edges={es:.3f}"
    else:
        gx, gy, gs = run_gray()
        ex, ey, es = run_edges()
        if es > gs:
            cx, cy, sc, tag = ex, ey, es, "edges"
        else:
            cx, cy, sc, tag = gx, gy, gs, "gray+clahe"
        detail = f"gray={gs:.3f} edges={es:.3f}"

    if USE_ORB_FALLBACK and det == "hybrid":
        ox, oy, os_ = orb_match_raw(work, templ_bgr, geom)
        if os_ > sc:
            cx, cy, sc, tag = ox, oy, os_, "orb"
        detail += f" orb={os_:.3f}"

    cx = int(round(cx * map_x))
    cy = int(round(cy * map_y))

    detail = f"{tag} | {detail}"
    if geom < 1.0:
        detail += f" | match_res={work.shape[1]}×{work.shape[0]}"

    if sc < threshold:
        return None, sc, detail
    return (cx, cy, sc), sc, detail


def main() -> int:
    tpl_path = TEMPLATE
    if not tpl_path.is_file():
        print(f"Template not found: {tpl_path}", file=sys.stderr)
        return 1

    templ = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if templ is None:
        print(f"Could not read image: {tpl_path}", file=sys.stderr)
        return 1

    tw, th = int(templ.shape[1]), int(templ.shape[0])
    print(
        f"Template pixels (W×H): {tw}×{th} | DETECTOR={DETECTOR} | multiscale={MULTISCALE_MATCH} "
        f"| MATCH_MAX_SCREEN_SIDE={MATCH_MAX_SCREEN_SIDE} (0=full res, slow)"
    )
    print(
        "Scores are correlation / learned confidence, not percent of pixels correct. "
        "Hybrid uses shape (edges) so the same graphic can score higher than raw gray."
    )

    region = REGION
    if region is None and USE_LEAGUE_WINDOW:
        region = get_league_monitor_region()
        if region:
            print(f"Using client window region: {region}")
        else:
            print("League/Riot window not found; searching full desktop.", file=sys.stderr)

    log_screen_setup(region)

    print("Running. Corner failsafe on. Ctrl+C to exit.")
    if region is not None:
        print(f"Search region: {region}")
    else:
        print("Search area: mss.monitors[0] (full virtual desktop).")
    print(
        f"threshold={THRESHOLD} interval={POLL_INTERVAL}s ORB={USE_ORB_FALLBACK} "
        f"| template={tpl_path}"
    )

    scales: tuple[float, ...] = TEMPLATE_SCALES
    if USE_WIDE_TEMPLATE_SCALES:
        scales = tuple(sorted(set(TEMPLATE_SCALES + TEMPLATE_SCALES_WIDE)))

    last_click = 0.0

    try:
        while True:
            screen, off_x, off_y = grab_screen(region)
            hit, raw_best, dbg = run_detection(
                screen, templ, THRESHOLD, scales, MULTISCALE_MATCH
            )
            now = time.monotonic()
            if DEBUG_LOG_EACH_LOOP:
                print(f"[debug] best={raw_best:.3f} (need {THRESHOLD}) — {dbg}")
            if hit:
                cx, cy, conf = hit
                sx = off_x + cx
                sy = off_y + cy
                if now - last_click < CLICK_COOLDOWN:
                    time.sleep(POLL_INTERVAL)
                    continue
                print(f"Match conf={conf:.3f} -> click ({sx}, {sy}) [{dbg}]")
                if not DRY_RUN:
                    pyautogui.click(sx, sy)
                last_click = now
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
