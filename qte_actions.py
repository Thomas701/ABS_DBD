"""Keyboard actions for the detected verdict, independent of screen capture."""
import random
import threading
import time

import keyboard


class KeyActions:
    def __init__(self, keys, cooldown_ms=500, good_percent=100, good_delay_ms=0):
        self.scan_codes = {}
        self.cooldown = 0
        self.good_percent = 100
        self.good_delay = 0.0
        self.pending = None                          # timer of a good press waiting for its delay
        self.last_press = None
        self.previous = None
        self.good_roll = 1.0
        self.lock = threading.Lock()
        self.held_code = None
        self.timer = None
        self.closed = False
        self.paused = False
        self.error = None
        self.configure(keys, cooldown_ms, good_percent, good_delay_ms)

    def configure(self, keys=None, cooldown_ms=None, good_percent=None, good_delay_ms=None):
        if cooldown_ms is not None and cooldown_ms < 0:
            raise ValueError("Le délai doit être positif ou nul.")
        if good_percent is not None and not 0 <= good_percent <= 100:
            raise ValueError("La préférence good doit être comprise entre 0 et 100 %.")
        if good_delay_ms is not None and not 0 <= good_delay_ms <= 1000:
            raise ValueError("Le délai de réponse good doit être compris entre 0 et 1000 ms.")
        scan_codes = None
        if keys is not None:
            scan_codes = {}
            for verdict, value in keys.items():
                key = value.strip()
                if not key:
                    continue
                try:
                    codes = keyboard.key_to_scan_codes(key)
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"Touche inconnue pour {verdict} : {key}") from exc
                scan_codes[verdict] = codes[0]
        with self.lock:
            if self.closed:
                raise ValueError("L'outil est arrêté.")
            if self.error is not None:
                raise self.error
            if scan_codes is not None and scan_codes != self.scan_codes:
                self._cancel_release_locked()
                self.scan_codes = scan_codes
            if cooldown_ms is not None:
                self.cooldown = cooldown_ms / 1000.0
            if good_percent is not None:
                self.good_percent = good_percent
            if good_delay_ms is not None:            # a press already waiting keeps its time
                self.good_delay = good_delay_ms / 1000.0

    def update(self, verdict):
        with self.lock:
            if self.closed:
                return
            if self.error is not None:
                raise self.error
            # One draw per continuous good passage, otherwise retries make every % act like 100%.
            if verdict != self.previous:
                self.good_roll = random.random() if verdict == "good" else 1.0
                self.previous = verdict
            if self.paused or verdict not in self.scan_codes:
                return
            if verdict == "good" and self.good_roll >= self.good_percent / 100.0:
                return
            now = time.monotonic()
            if self.held_code is not None or self.pending is not None or (
                self.last_press is not None and now - self.last_press < self.cooldown
            ):
                return
            code = self.scan_codes[verdict]
            if verdict == "good" and self.good_delay > 0:
                # The press happens after the delay even if the verdict has changed meanwhile;
                # until then no other key is pressed.
                timer = threading.Timer(self.good_delay, lambda: self._delayed_press(timer, code))
                self.pending = timer
                timer.daemon = True
                try:
                    timer.start()
                except BaseException:
                    self.pending = None
                    raise
                return
            self._press_locked(code)

    def _press_locked(self, code):
        duration = random.triangular(0.060, 0.140, 0.090)
        self.held_code = code
        try:
            keyboard.press(self.held_code)
            # Only key-up is delayed; detection and the initial key-down stay responsive.
            timer = threading.Timer(duration, lambda: self._release(timer))
            self.timer = timer
            timer.daemon = True
            timer.start()
        except BaseException:
            self._release_locked()
            raise

    def _release_locked(self):
        if self.held_code is not None:
            keyboard.release(self.held_code)
            self.held_code = None
            self.last_press = time.monotonic()
        self.timer = None

    def _release(self, timer):
        with self.lock:
            if timer is not self.timer:
                return
            try:
                self._release_locked()
            except Exception as exc:
                self.error = exc

    def _delayed_press(self, timer, code):
        with self.lock:
            if timer is not self.pending:            # cancelled (pause, key change, close)
                return
            self.pending = None
            if self.closed or self.paused or self.error is not None:
                return
            try:
                self._press_locked(code)
            except Exception as exc:
                self.error = exc

    def _cancel_release_locked(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        if self.timer is not None:
            self.timer.cancel()
        try:
            self._release_locked()
        except Exception as exc:
            self.error = exc
            raise

    def set_paused(self, paused):
        with self.lock:
            self.paused = paused
            if paused:
                self._cancel_release_locked()

    def release_held(self):
        with self.lock:
            self._cancel_release_locked()

    def close(self):
        with self.lock:
            self.closed = True
            self._cancel_release_locked()
