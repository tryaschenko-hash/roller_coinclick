import cv2
import numpy as np
import mss
import pyautogui
import keyboard
import time
import random
import math
from collections import deque

pyautogui.PAUSE = 0

GAME_REGION = [533, 185, 910, 678]
GROUND_Y = 600
SKIP_TOP = 160
CLICK_MIN_Y = 280
MIN_AREA = 200
WIN_COINS = 999
CLICK_COOLDOWN = 0.02
MAX_CLICKS = 1000
AUTO_OFF_SEC = 180
TOGGLE_KEY = "F6"
EXIT_KEY = "F8"
DRY_RUN = False

COUNTDOWN_TIMEOUT = 6.0
TRACK_HISTORY = 15  # frames (~0.5s at 30fps)


def fast_click(x, y):
    if DRY_RUN:
        return
    jx = x + random.randint(-3, 3)
    jy = y + random.randint(-3, 3)
    pyautogui.click(jx, jy, _pause=False)


class Tracker:
    def __init__(self, max_age=TRACK_HISTORY):
        self.tracks = {}
        self.next_id = 0
        self.max_age = max_age

    def update(self, objects):
        new_tracks = {}
        used = set()
        for tid, t in self.tracks.items():
            best_d = 50
            best_obj = None
            best_idx = -1
            for i, obj in enumerate(objects):
                if i in used:
                    continue
                d = math.hypot(t["cx"] - obj[0], t["cy"] - obj[1])
                if d < best_d:
                    best_d = d
                    best_obj = obj
                    best_idx = i
            if best_obj is not None:
                used.add(best_idx)
                ages = t["ages"] + [(best_obj[2], best_obj[3])]
                if len(ages) > self.max_age:
                    ages = ages[-self.max_age:]
                new_tracks[tid] = {
                    "cx": best_obj[0], "cy": best_obj[1],
                    "w": best_obj[2], "h": best_obj[3],
                    "ages": ages, "type": "unknown",
                }
        for i, obj in enumerate(objects):
            if i in used:
                continue
            tid = self.next_id
            self.next_id += 1
            new_tracks[tid] = {
                "cx": obj[0], "cy": obj[1],
                "w": obj[2], "h": obj[3],
                "ages": [(obj[2], obj[3])], "type": "unknown",
            }
        self.tracks = new_tracks
        self._classify_all()

    def _classify_all(self):
        for tid, t in self.tracks.items():
            ages = t["ages"]
            if len(ages) < 6:
                t["type"] = "unknown"
                continue
            aspects = [min(w, h) / max(w, h) if max(w, h) > 0 else 1.0 for w, h in ages]
            asp_range = max(aspects) - min(aspects)
            if asp_range > 0.12:
                ws = np.array([a[0] for a in ages], dtype=np.float32)
                w_cv = np.std(ws) / np.mean(ws) if np.mean(ws) > 0 else 0
                if w_cv > 0.03:
                    t["type"] = "coin"
                else:
                    t["type"] = "unknown"
            elif asp_range < 0.05:
                t["type"] = "stable"
            else:
                t["type"] = "unknown"

    def get_confirmed_coins(self, min_frames=8):
        return [(t["cx"], t["cy"], t["w"], t["h"])
                for t in self.tracks.values()
                if t["type"] == "coin" and len(t["ages"]) >= min_frames]

    def clear(self):
        self.tracks.clear()
        self.next_id = 0


class Detector:
    def find_cyan_button(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(hsv, np.array((80, 120, 100)), np.array((100, 255, 255)))
        cyan = cv2.dilate(cyan, None, iterations=2)
        cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, None, iterations=2)
        cnts, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_area = None, 0
        for c in cnts:
            a = cv2.contourArea(c)
            x, y, cw, ch = cv2.boundingRect(c)
            if 300 < a < 25000 and 40 < cw < 400 and 12 < ch < 80:
                if a > best_area:
                    best_area = a
                    best = (x + cw // 2, y + ch // 2)
        return best

    def detect_white(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 60, 255]))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, None, iterations=2)

        cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        for c in cnts:
            a = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if y < SKIP_TOP or y > GROUND_Y:
                continue
            if a < MIN_AREA or w < 15 or h < 15:
                continue
            objects.append((x + w // 2, y + h // 2, w, h))
        return objects

    def is_dark(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.mean(gray)[0] < 50


class CoinBot:
    def __init__(self):
        self.active = False
        self.running = False
        self.start_time = 0.0
        self.click_count = 0
        self.last_report = 0.0
        self.sct = mss.MSS()
        self.reg = {"left": GAME_REGION[0], "top": GAME_REGION[1],
                     "width": GAME_REGION[2], "height": GAME_REGION[3]}
        self.det = Detector()
        self.tracker = Tracker()
        self.last_click = 0.0
        self.clicked = deque(maxlen=80)
        self.consumed_positions = deque(maxlen=200)
        self._dbg_cnt = 0

    def toggle(self):
        self.active = not self.active
        print(f"[Bot] {'ON' if self.active else 'OFF'}")
        if self.active:
            self.last_click = time.time()
            self.start_time = time.time()
            self.click_count = 0
            self.dark_since = None
            self.no_coin_since = None
            self.clicked.clear()
            self.tracker.clear()
            self.consumed_positions.clear()
            self._dbg_cnt = 0

    def click_coin(self, cx, cy):
        ax = cx + self.reg["left"]
        ay = cy + self.reg["top"]
        print(f"[Bot] CLICK at ({cx},{cy}) region = ({ax},{ay}) screen")
        fast_click(ax, ay)
        self.last_click = time.time()
        self.clicked.append((cx, cy, time.time()))
        self.click_count += 1

    def run(self):
        print(f"[Bot] {TOGGLE_KEY}=toggle, {EXIT_KEY}=exit")
        print(f"[Bot] Region: {self.reg}")
        keyboard.add_hotkey(TOGGLE_KEY, self.toggle)
        keyboard.add_hotkey(EXIT_KEY, lambda: setattr(self, 'running', False))
        print("[Bot] Ready. Press F6 to start.")

        self.running = True
        phase = "idle"
        phase_start = 0.0

        while self.running:
            if not self.active:
                time.sleep(0.05)
                continue

            if self.click_count >= MAX_CLICKS or time.time() - self.start_time > AUTO_OFF_SEC:
                print(f"[Bot] Stopping (clicks={self.click_count} / time={time.time()-self.start_time:.0f}s)")
                self.active = False
                continue

            try:
                img = self.sct.grab(self.reg)
                frame = np.array(img)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                now = time.time()

                # --- IDLE: find start button ---
                if phase == "idle":
                    btn = self.det.find_cyan_button(frame)
                    if btn:
                        bx, by = btn
                        print(f"[Bot] Found START button at ({bx},{by})")
                        fast_click(bx + self.reg["left"], by + self.reg["top"])
                        phase = "countdown"
                        phase_start = now
                        print("[Bot] Clicked START")
                        time.sleep(0.3)
                    else:
                        time.sleep(0.1)
                    continue

                # --- COUNTDOWN: wait for coins ---
                if phase == "countdown":
                    objects = self.det.detect_white(frame)
                    if len(objects) > 0 or (now - phase_start > COUNTDOWN_TIMEOUT):
                        if objects:
                            print(f"[Bot] Countdown done, {len(objects)} objects.")
                        else:
                            print(f"[Bot] Countdown timeout.")
                        phase = "play"
                        phase_start = now
                    else:
                        time.sleep(0.05)
                    continue

                # --- PLAY: click coins ---
                if phase == "play":
                    if self.det.is_dark(frame):
                        self.tracker.update([])
                        if len(self.tracker.tracks) == 0:
                            if self.dark_since is None:
                                self.dark_since = now
                            elif now - self.dark_since > 1.5:
                                print(f"[Bot] Game Over! ({self.click_count} coins)")
                                self.active = False
                                continue
                    else:
                        self.dark_since = None

                    if self.click_count >= WIN_COINS:
                        print(f"[Bot] Won! {WIN_COINS} coins collected.")
                        self.active = False
                        continue

                    objects = self.det.detect_white(frame)
                    self.tracker.update(objects)
                    coins = self.tracker.get_confirmed_coins()

                    # Debug save every 30 frames
                    self._dbg_cnt += 1
                    if self._dbg_cnt % 30 == 0:
                        dbg = frame.copy()
                        for cx, cy, w, h in coins:
                            cv2.rectangle(dbg, (cx - w // 2, cy - h // 2),
                                          (cx + w // 2, cy + h // 2), (0, 255, 0), 2)
                        for t in self.tracker.tracks.values():
                            if t["type"] == "stable":
                                cv2.rectangle(dbg, (t["cx"] - t["w"] // 2, t["cy"] - t["h"] // 2),
                                              (t["cx"] + t["w"] // 2, t["cy"] + t["h"] // 2), (255, 0, 255), 2)
                        cv2.imwrite(f"screen/dbg_{self._dbg_cnt}.png", dbg)

                    # Win: game ended (no coins for 5s)
                    if len(coins) == 0:
                        if self.no_coin_since is None:
                            self.no_coin_since = now
                        elif now - self.no_coin_since > 5.0:
                            print(f"[Bot] Won! (no coins for 5s, clicks={self.click_count})")
                            self.active = False
                            continue
                    else:
                        self.no_coin_since = None

                    if now - self.last_report > 2:
                        n_stable = sum(1 for t in self.tracker.tracks.values() if t["type"] == "stable")
                        n_unk = sum(1 for t in self.tracker.tracks.values() if t["type"] == "unknown")
                        print(f"[Bot] coins={len(coins)} stable={n_stable} unk={n_unk} clicks={self.click_count}")
                        self.last_report = now

                    if not coins:
                        time.sleep(0.01)
                        continue

                    # Score: lowest Y = most urgent
                    targets = []
                    for cx, cy, cw, ch in coins:
                        if cy > GROUND_Y or cy < CLICK_MIN_Y:
                            continue
                        same = False
                        for pcx, pcy, pt in self.consumed_positions:
                            if math.hypot(cx - pcx, cy - pcy) < 50 and now - pt < 5.0:
                                same = True
                                break
                        if same:
                            continue
                        dup = False
                        for pcx, pcy, pt in self.clicked:
                            if math.hypot(cx - pcx, cy - pcy) < 25 and now - pt < 0.3:
                                dup = True
                                break
                        if dup:
                            continue
                        targets.append((cy, cx, cy))

                    targets.sort(key=lambda x: x[0])
                    for s_cy, cx, cy in targets[:1]:
                        self.consumed_positions.append((cx, cy, now))
                        if not DRY_RUN:
                            if now - self.last_click < CLICK_COOLDOWN:
                                time.sleep(0.002)
                                now = time.time()
                            if now - self.last_click < CLICK_COOLDOWN:
                                continue
                            self.click_coin(cx, cy)
                            now = time.time()
                        else:
                            print(f"[Dry] would click ({cx},{cy})")
                    continue

            except Exception as e:
                print(f"[Bot] Error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(0.1)

        print(f"[Bot] Stopped. Clicks: {self.click_count}")


if __name__ == "__main__":
    import sys
    if "--dry-run" in sys.argv:
        DRY_RUN = True
        print("=== DRY RUN (no clicks) ===")
    else:
        print("=== Coin Clicker Bot ===")
    print("F6=start/stop, F8=exit")
    print()
    try:
        CoinBot().run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
