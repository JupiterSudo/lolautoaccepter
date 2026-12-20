"""
Ban assist: after a queue is accepted, wait until the user is away (no keyboard or mouse
input for IDLE_SECONDS), then OCR the screen in a background thread. When the red ban search
box appears, ban the first available champion from BAN_PLAN. Any physical key press or mouse
movement while it runs cancels it until the next accept; the accept watcher keeps running.

With SAVE_DEBUG_FRAMES on, each new screen read is saved to OCR_DEBUG_DIR for tuning.

OCR backend: RapidOCR (PaddleOCR PP-OCR models on ONNX Runtime). Runs locally on CPU.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pyautogui

# --- CONFIG (edit these) -------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

# Seconds with no physical keyboard or mouse input after an accept before OCR starts.
IDLE_SECONDS = 20
# How often the idle time is checked while waiting (seconds).
IDLE_POLL = 0.25
# Wait between OCR passes (seconds). One full 4K frame takes about 1.3 s on CPU.
OCR_INTERVAL = 1.0
# Frames larger than this (pixels, either side) are OCR'd in overlapping tiles.
OCR_TILE_SIDE = 3840
OCR_TILE_OVERLAP = 200
# OCR lines below this recognition confidence are dropped.
OCR_MIN_SCORE = 0.6

# Save each new screen the OCR reads (JPEG + text) for building the ban sequence.
SAVE_DEBUG_FRAMES = True
OCR_DEBUG_DIR = SCRIPT_DIR / "ocr_debug"
MAX_DEBUG_FRAMES = 300

# Champions to ban, in order of preference, per position. Filled in once we have data.
# Keys follow the client's position names.
BAN_PLAN: dict[str, list[str]] = {
    "top": [],
    "jungle": [],
    "middle": [],
    "bottom": [],
    "utility": [],
    # Used when the position cannot be read from the screen.
    "any": [],
}

# Whole-word, case-insensitive words that may name a position on screen.
# Placeholder guesses: check them against the saved OCR text before relying on them.
ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "top": ("top",),
    "jungle": ("jungle",),
    "middle": ("mid", "middle"),
    "bottom": ("bot", "bottom", "adc"),
    "utility": ("support",),
}
# Champ select has a champion search box labelled "Search". During bans it is tinted red
# (search 2.png), during picks blue (search1.png). Ban phase = "Search" box with a red tint.
SEARCH_LABEL = "search"
# Ban if red beats both blue and green by this much in the box background.
# Measured background BGR: ban (2, 1, 14-15), pick (10, 6, 2).
BAN_SEARCH_MIN_RED = 4.0
# The box background is near-black and flat; this rejects other "Search" text on busy or light
# backgrounds (browsers, terminals) that happens to look reddish.
SEARCH_BG_MAX_CHANNEL = 40.0
SEARCH_BG_MAX_STD = 6.0

# Ban sequence: click the ban search, type the name, Enter, find the name label under the
# filtered portrait, scan up to the portrait's bottom edge and click just inside it.
TYPE_INTERVAL = 0.03          # seconds between typed characters
AFTER_SEARCH_WAIT = 0.8       # seconds for the grid to filter after Enter
# Colour jump (sum of |dB|+|dG|+|dR| against the background above the label) that marks the
# portrait's bottom edge.
PORTRAIT_EDGE_DIFF = 60.0
PORTRAIT_SCAN_MAX = 300       # pixels to scan upward from the label
# A hovered ban should lock in when the timer runs out (unverified). Set True to also click
# the lock-in button, found by OCR text BAN_BUTTON_LABEL below the grid.
CLICK_BAN_BUTTON = False
BAN_BUTTON_LABEL = "ban"
# -------------------------------------------------------------------------


class OcrLine(NamedTuple):
    """One line of recognised text; box is in screen coordinates."""

    text: str
    score: float
    left: int
    top: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2


class RapidOcrEngine:
    """Thin wrapper so the backend can be swapped without touching the loop."""

    def __init__(self) -> None:
        from rapidocr import RapidOCR  # imported here so a missing package only disables this feature

        self._engine = RapidOCR(params={"Global.log_level": "error"})

    def read(
        self, bgr: np.ndarray, offset_x: int = 0, offset_y: int = 0, words: bool = False
    ) -> list[OcrLine]:
        """
        OCR the frame. With ``words=True`` each entry is one word with its own box (for clicking a
        word inside a longer line); otherwise each entry is a whole line. Frames wider/taller than OCR_TILE_SIDE (e.g. a multi-monitor desktop)
        are split into overlapping tiles: the detector shrinks big images, which loses small text.
        """
        height, width = bgr.shape[:2]
        if max(height, width) <= OCR_TILE_SIDE:
            return self._read_tile(bgr, offset_x, offset_y, words)
        step = OCR_TILE_SIDE - OCR_TILE_OVERLAP
        lines: list[OcrLine] = []
        for top in range(0, max(1, height - OCR_TILE_OVERLAP), step):
            for left in range(0, max(1, width - OCR_TILE_OVERLAP), step):
                tile = bgr[top : top + OCR_TILE_SIDE, left : left + OCR_TILE_SIDE]
                for line in self._read_tile(tile, offset_x + left, offset_y + top, words):
                    # Text inside an overlap strip is read twice; keep the first copy.
                    if not any(
                        line.text == kept.text
                        and abs(line.center[0] - kept.center[0]) < 8
                        and abs(line.center[1] - kept.center[1]) < 8
                        for kept in lines
                    ):
                        lines.append(line)
        return lines

    def _read_tile(self, bgr: np.ndarray, offset_x: int, offset_y: int, words: bool) -> list[OcrLine]:
        result = self._engine(np.ascontiguousarray(bgr), return_word_box=words)
        if not result.txts:
            return []
        if words:
            entries = [(w[0], w[1], w[2]) for line in (result.word_results or ()) for w in line]
        else:
            entries = list(zip(result.txts, result.scores, result.boxes))
        lines: list[OcrLine] = []
        for text, score, box in entries:
            if float(score) < OCR_MIN_SCORE:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            left, top = int(min(xs)), int(min(ys))
            lines.append(
                OcrLine(
                    text=str(text),
                    score=float(score),
                    left=offset_x + left,
                    top=offset_y + top,
                    width=int(max(xs)) - left,
                    height=int(max(ys)) - top,
                )
            )
        return lines


def find_text(lines: list[OcrLine], target: str) -> list[OcrLine]:
    """Entries containing ``target`` (case-insensitive), best OCR confidence first."""
    needle = target.lower()
    return sorted((line for line in lines if needle in line.text.lower()), key=lambda line: -line.score)


def search_box_tint(bgr: np.ndarray, label: OcrLine, offset_x: int, offset_y: int) -> float:
    """
    How much red leads blue and green in the background just right of a "Search" label.
    Positive = red (ban search), negative = blue (pick search). 0.0 when the background is not
    the flat, near-black of the champ-select box.
    """
    height, width = bgr.shape[:2]
    left = label.left - offset_x + label.width + label.height // 2
    right = min(width, left + label.width * 3)
    top = max(0, label.top - offset_y)
    bottom = min(height, top + label.height)
    if right - left < 4 or bottom - top < 4:
        return 0.0
    pixels = bgr[top:bottom, left:right].reshape(-1, 3).astype(np.float32)
    blue, green, red = pixels.mean(axis=0)
    if max(blue, green, red) > SEARCH_BG_MAX_CHANNEL or float(pixels.std(axis=0).max()) > SEARCH_BG_MAX_STD:
        return 0.0
    return float(red - max(blue, green))


def find_ban_search(
    bgr: np.ndarray, words: list[OcrLine], offset_x: int, offset_y: int
) -> OcrLine | None:
    """The "Search" label of the red ban search box, or None if the ban search is not on screen."""
    for label in words:
        if label.text.strip().lower() != SEARCH_LABEL:
            continue
        if search_box_tint(bgr, label, offset_x, offset_y) >= BAN_SEARCH_MIN_RED:
            return label
    return None


def _has_word(lines: list[OcrLine], words: tuple[str, ...]) -> list[OcrLine]:
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    return [line for line in lines if pattern.search(line.text)]


def analyze(
    bgr: np.ndarray, words: list[OcrLine], offset_x: int, offset_y: int
) -> tuple[OcrLine | None, set[str]]:
    """(ban search box label or None, positions named on screen; role words still placeholders)."""
    ban_search = find_ban_search(bgr, words, offset_x, offset_y)
    roles = {role for role, keywords in ROLE_KEYWORDS.items() if _has_word(words, keywords)}
    return ban_search, roles


def normalize_name(text: str) -> str:
    """Lowercase letters and digits only: "Kai'Sa" == "kaisa", "Nunu & Willump" == "nunuwillump"."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def find_champion_label(lines: list[OcrLine], champion: str, search_label: OcrLine) -> OcrLine | None:
    """
    The champion's name label in the grid: an exact (normalized) line match below the search box.
    The typed name in the search box itself also matches, so anything on its row or above is ignored.
    """
    wanted = normalize_name(champion)
    below = search_label.top + search_label.height * 2
    hits = [line for line in lines if normalize_name(line.text) == wanted and line.top > below]
    if not hits:
        return None
    return min(hits, key=lambda line: (line.top, line.left))  # first grid slot


def find_portrait_above(
    bgr: np.ndarray, label: OcrLine, offset_x: int, offset_y: int
) -> tuple[int, int] | None:
    """
    Scan straight up from the name label to the first big colour change (the portrait's bottom
    edge) and return a screen point just inside the portrait, or None if no edge was found.
    """
    height, width = bgr.shape[:2]
    cx = label.center[0] - offset_x
    half = max(2, label.height // 4)
    x0, x1 = max(0, cx - half), min(width, cx + half + 1)
    start = label.top - offset_y - 2
    if start < 3 or x1 - x0 < 1:
        return None

    def row_colour(y: int) -> np.ndarray:
        return np.median(bgr[y, x0:x1].astype(np.float32), axis=0)

    background = np.median(bgr[start - 2 : start + 1, x0:x1].reshape(-1, 3).astype(np.float32), axis=0)
    for y in range(start, max(-1, start - PORTRAIT_SCAN_MAX), -1):
        if float(np.abs(row_colour(y) - background).sum()) > PORTRAIT_EDGE_DIFF:
            inset = max(10, label.height)  # step past the edge/frame into the picture
            return cx + offset_x, max(0, y - inset) + offset_y
    return None


class Cancelled(Exception):
    """The user pressed a key, clicked or moved the mouse while the worker was busy."""


class BanAssist:
    """
    Background worker. Call ``arm()`` after each Accept click; call ``stop()`` on exit.

    States: idle (not armed) -> waiting (armed, counting idle time) -> busy (OCR loop and ban).
    Physical keyboard/mouse input while waiting restarts the idle countdown. While busy, it
    cancels the worker and disarms it until the next Accept. The accept watcher in the main
    loop is not affected. The script's own clicks and typing are not counted (see input_watch).
    """

    def __init__(self, grab: Callable[[], tuple[np.ndarray, int, int]]) -> None:
        from input_watch import InputWatch  # Windows only; raises OSError elsewhere

        self._grab = grab
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._armed = False
        self._busy = False
        self._armed_at = time.monotonic()
        self._engine: RapidOcrEngine | None = None
        self._last_text_key: tuple[str, ...] = ()
        self._frames_saved = 0
        self._input = InputWatch(on_input=self._on_user_input)
        self._thread = threading.Thread(target=self._run, name="ban-assist", daemon=True)
        self._thread.start()

    @property
    def active(self) -> bool:
        """True while OCR or a ban is running; the main loop should not exit then."""
        return self._busy

    def arm(self) -> None:
        """Start (or restart) the idle countdown. Call right after the script clicks Accept."""
        self._armed_at = time.monotonic()
        self._armed = True
        print(f"[ban] armed: OCR starts after {IDLE_SECONDS}s with no keyboard or mouse input.")

    def stop(self) -> None:
        self._stop.set()
        self._cancel.set()
        self._thread.join(timeout=5)
        self._input.stop()

    # --- input / cancellation --------------------------------------------

    def _on_user_input(self) -> None:
        """Called from the hook thread on every physical key or mouse event. Must stay fast."""
        if self._busy:
            self._cancel.set()

    def _idle_for(self) -> float:
        """Seconds without physical input, counted from the last Accept at most."""
        return time.monotonic() - max(self._input.last_input, self._armed_at)

    def _check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled

    def _wait(self, seconds: float) -> None:
        """Sleep, waking at once (with Cancelled) on user input or stop()."""
        if self._cancel.wait(seconds):
            raise Cancelled

    def _click(self, x: int, y: int) -> None:
        self._check()
        pyautogui.click(x, y)

    def _type(self, text: str) -> None:
        for char in text:
            self._check()
            pyautogui.write(char)
            self._wait(TYPE_INTERVAL)

    def _press(self, *keys: str) -> None:
        self._check()
        if len(keys) > 1:
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press(keys[0])

    def _read(self, words: bool = False) -> tuple[np.ndarray, int, int, list[OcrLine]]:
        self._check()
        bgr, offset_x, offset_y = self._grab()
        lines = self._engine.read(bgr, offset_x, offset_y, words=words)
        self._check()  # OCR takes ~1 s: the user may have come back meanwhile
        return bgr, offset_x, offset_y, lines

    # --- ban sequence ------------------------------------------------------

    def _execute_ban(self, role: str, ban_search: OcrLine) -> bool:
        """Try each champion in the plan for ``role``. True once one is clicked (hovered/banned)."""
        plan = BAN_PLAN.get(role) or BAN_PLAN.get("any") or []
        if not plan:
            print(f"[ban] ban phase seen (role={role}) but BAN_PLAN has no champions for it.")
            return False
        for champion in plan:
            self._click(*ban_search.center)
            self._press("ctrl", "a")
            self._type(champion)
            self._press("enter")
            self._wait(AFTER_SEARCH_WAIT)

            bgr, offset_x, offset_y, lines = self._read()
            label = find_champion_label(lines, champion, ban_search)
            if label is None:
                print(f"[ban] {champion}: name not found under the search box (banned already?), next.")
                continue
            target = find_portrait_above(bgr, label, offset_x, offset_y)
            if target is None:
                print(f"[ban] {champion}: no portrait edge above its label at {label.center}, next.")
                continue
            print(f"[ban] {champion} ({role}): clicking portrait at {target}")
            self._click(*target)
            if CLICK_BAN_BUTTON:
                self._click_ban_button(ban_search)
            return True
        print(f"[ban] none of {plan} could be found.")
        return False

    def _click_ban_button(self, ban_search: OcrLine) -> None:
        self._wait(0.4)
        _bgr, _ox, _oy, words = self._read(words=True)
        buttons = [w for w in words if w.text.strip().lower() == BAN_BUTTON_LABEL and w.top > ban_search.top]
        if not buttons:
            print("[ban] lock-in button not found; leaving the champion hovered.")
            return
        button = max(buttons, key=lambda w: w.top)  # the lock-in button sits under the grid
        print(f"[ban] clicking lock-in at {button.center}")
        self._click(*button.center)

    # --- worker ----------------------------------------------------------

    def _run(self) -> None:
        try:
            self._engine = RapidOcrEngine()
        except Exception as exc:  # missing package or model load failure: disable the feature only
            print(f"[ban] OCR unavailable, ban assist disabled: {exc}")
            return
        while not self._stop.is_set():
            if not self._armed or self._idle_for() < IDLE_SECONDS:
                self._stop.wait(IDLE_POLL)
                continue
            self._busy = True
            self._cancel.clear()
            try:
                self._read_loop()
            except Cancelled:
                if not self._stop.is_set():
                    print("[ban] user input: ban assist cancelled until the next accept (accept watcher still running).")
            except pyautogui.FailSafeException:
                print("[ban] mouse in a screen corner (pyautogui failsafe): ban assist cancelled.")
            except Exception as exc:  # never take the accept loop down with us
                print(f"[ban] error, ban assist cancelled: {exc!r}")
            finally:
                self._armed = False
                self._busy = False

    def _read_loop(self) -> None:
        print(f"[ban] no input for {IDLE_SECONDS}s: starting OCR.")
        while True:
            started = time.monotonic()
            bgr, offset_x, offset_y, words = self._read(words=True)
            ban_search, roles = analyze(bgr, words, offset_x, offset_y)
            self._log_if_changed(bgr, words, time.monotonic() - started, ban_search, roles)
            if ban_search is not None:
                role = next(iter(roles)) if len(roles) == 1 else "any"
                if self._execute_ban(role, ban_search):
                    print("[ban] ban done.")
                    return
            self._wait(OCR_INTERVAL)

    def _log_if_changed(
        self,
        bgr: np.ndarray,
        lines: list[OcrLine],
        elapsed: float,
        ban_search: OcrLine | None,
        roles: set[str],
    ) -> None:
        key = tuple(sorted(line.text.strip().lower() for line in lines))
        if key == self._last_text_key:
            return
        self._last_text_key = key
        ban_at = f"at {ban_search.center}" if ban_search else "no"
        print(f"[ban] OCR {elapsed:.2f}s: {len(lines)} words | ban search: {ban_at} | roles={sorted(roles) or '-'}")
        if not SAVE_DEBUG_FRAMES or self._frames_saved >= MAX_DEBUG_FRAMES:
            return
        try:
            OCR_DEBUG_DIR.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                jpg.tofile(str(OCR_DEBUG_DIR / f"{stamp}.jpg"))
            text = "\n".join(
                f"{line.score:.2f}\t{line.left},{line.top},{line.width},{line.height}\t{line.text}"
                for line in lines
            )
            (OCR_DEBUG_DIR / f"{stamp}.txt").write_text(text, encoding="utf-8")
            self._frames_saved += 1
        except OSError as exc:
            print(f"[ban] could not save debug frame: {exc}")
