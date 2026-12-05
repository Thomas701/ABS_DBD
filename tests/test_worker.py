import unittest
from unittest.mock import patch

import numpy as np

import live


class FakeCapture:
    """Stands in for ScreenCapture: returns a frame, or None (screen unchanged) from a script."""

    def __init__(self, method="auto", frames=None, when_done=None):
        self.frames = frames
        self.when_done = when_done                   # called once the scripted frames are used up
        self.monitors = [{}, {}, {}]

    def method_for(self, box):
        return "fake"

    def grab(self, box):
        if self.frames:
            frame = self.frames.pop(0)
            if not self.frames and self.when_done:
                self.when_done()
            return None if frame is None else np.zeros((4, 4, 4), np.uint8)
        return np.zeros((4, 4, 4), np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.args = live.build_parser().parse_args(["--key-good", "space", "--fps", "0", "--no-boost"])
        for item in (patch("live.ScreenCapture", FakeCapture),
                     patch("live.capture_box", return_value={}),
                     patch("qte_actions.keyboard.key_to_scan_codes", return_value=(57,)),
                     patch("qte_actions.threading.Timer")):
            item.start()
            self.addCleanup(item.stop)

    def test_inference_continues_during_hold_and_stop_releases(self):
        frames = []

        def classify(img):
            frames.append(img)
            if len(frames) == 3:
                worker.stop()
            return np.array([0, 0, 1])

        worker = live.Worker(self.args, classify)
        with patch("qte_actions.keyboard.press") as press, patch("qte_actions.keyboard.release") as release:
            worker.run()
            press.assert_called_once_with(57)
            release.assert_called_once_with(57)
        self.assertEqual(len(frames), 3)
        self.assertIsNone(worker.error)
        self.assertFalse(worker.running)
        self.assertTrue(worker.actions.closed)

    def test_inference_error_releases_held_key(self):
        error = RuntimeError("inference failed")
        frames = iter([np.array([0, 0, 1]), error])

        def classify(img):
            result = next(frames)
            if isinstance(result, Exception):
                raise result
            return result

        worker = live.Worker(self.args, classify)
        with patch("qte_actions.keyboard.press") as press, patch("qte_actions.keyboard.release") as release:
            worker.run()
            press.assert_called_once_with(57)
            release.assert_called_once_with(57)
        self.assertIs(worker.error, error)
        self.assertIsNone(worker.actions.held_code)

    def test_settings_change_without_replacing_classifier(self):
        classifier = lambda img: np.array([0, 0, 1])
        worker = live.Worker(self.args, classifier)
        worker.configure({"keys": {"good": "enter", "standard": "", "bad": ""},
                          "cooldown_ms": 800, "good_percent": 25, "seuil": 0.65, "preview": True})
        self.assertIs(worker.clf, classifier)
        self.assertEqual((self.args.key_good, self.args.cooldown_ms, self.args.good_percent,
                          self.args.seuil, self.args.preview), ("enter", 800, 25, 0.65, True))
        self.assertEqual(worker.actions.cooldown, 0.8)
        self.assertEqual(worker.actions.good_percent, 25)

    def test_switching_screen_discards_in_flight_result(self):
        self.args.key_standard = "enter"
        frames = []

        def classify(img):
            frames.append(img)
            if len(frames) == 1:
                worker.configure({"monitor": 2})
                return np.array([0, 0, 1])
            if len(frames) == 3:
                worker.stop()
            return np.array([0, 1, 0])

        codes = {"space": (57,), "enter": (28,)}
        with patch("qte_actions.keyboard.key_to_scan_codes", side_effect=codes.__getitem__), \
             patch("live.capture_box", side_effect=lambda args, sct: {"monitor": args.monitor}), \
             patch("qte_actions.keyboard.press") as press, patch("qte_actions.keyboard.release") as release:
            worker = live.Worker(self.args, classify)
            worker.run()
            press.assert_called_once_with(28)
            release.assert_called_once_with(28)
        self.assertEqual(worker.capture_revision, 1)
        self.assertEqual(self.args.monitor, 2)
        self.assertIsNone(worker.error)

    def test_unchanged_screen_reuses_last_analysis_without_inference(self):
        self.args.cooldown_ms = 0
        script = [None, "frame", None, None, None]   # nothing yet, one frame, then a static screen
        frames = []
        decided = []

        def classify(img):
            frames.append(img)
            return np.array([0, 0, 1])

        with patch("live.ScreenCapture", lambda method: FakeCapture(method, script, lambda: worker.stop())), \
             patch("qte_actions.keyboard.press") as press, patch("qte_actions.keyboard.release"):
            worker = live.Worker(self.args, classify)
            real_decide = worker.decide
            worker.decide = lambda probs: decided.append(probs) or real_decide(probs)
            worker.run()
        self.assertEqual(len(frames), 1)                 # static frames are not re-analysed
        self.assertEqual(len(decided), 3)                # but still re-decided (threshold, key repeats)
        self.assertEqual(worker.result[0], "good")
        self.assertEqual(press.call_count, 1)            # key is held: no second press
        self.assertIsNone(worker.error)

    def test_no_stale_verdict_after_switching_screen_on_static_frames(self):
        script = ["frame", None, None, None]
        boxes = iter([{"monitor": 1}] + [{"monitor": 2}] * 4)
        decided = []

        with patch("live.ScreenCapture", lambda method: FakeCapture(method, script, lambda: worker.stop())), \
             patch("live.capture_box", side_effect=lambda args, cap: next(boxes)), \
             patch("qte_actions.keyboard.press"), patch("qte_actions.keyboard.release"):
            worker = live.Worker(self.args, lambda img: np.array([0, 0, 1]))
            real_decide = worker.decide
            worker.decide = lambda probs: decided.append(probs) or real_decide(probs)
            worker.run()
        self.assertEqual(len(decided), 1)                # only the frame of screen 1 was decided


if __name__ == "__main__":
    unittest.main()
