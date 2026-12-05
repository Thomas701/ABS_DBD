import os
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

import numpy as np
from PIL import Image

import live
import qte_screenshots
from qte_screenshots import Screenshots, check_folder


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        item = patch("qte_screenshots.SETTINGS_FILE", self.tmp / "appdata" / "settings.json")
        item.start()
        self.addCleanup(item.stop)


class ScreenshotsTests(TempDirTest):
    def test_one_capture_per_passage_of_a_chosen_verdict(self):
        shots = Screenshots(self.tmp / "caps", ["good", "standard"])
        seq = ["bad", "good", "good", "standard", "standard", "bad", "good"]
        got = [shots.wants(v, now=float(i)) for i, v in enumerate(seq)]
        self.assertEqual(got, [False, True, False, True, False, False, True])

    def test_flickering_verdict_is_captured_once_per_half_second(self):
        shots = Screenshots(self.tmp / "caps", ["good"])
        got = [shots.wants(v, now=t) for v, t in
               (("good", 0.0), ("bad", 0.1), ("good", 0.2), ("bad", 0.3), ("good", 0.6))]
        self.assertEqual(got, [True, False, False, False, True])

    def test_nothing_chosen_creates_no_folder(self):
        shots = Screenshots(self.tmp / "caps", [])
        self.assertFalse(shots.wants("good"))
        self.assertFalse((self.tmp / "caps").exists())
        shots.configure(verdicts=["bad"])
        self.assertTrue((self.tmp / "caps").is_dir())

    def test_saved_in_verdict_subfolder_with_true_colours(self):
        shots = Screenshots(self.tmp / "caps", ["good"])
        img = np.zeros((6, 8, 4), np.uint8)
        img[..., 2] = 200                                 # BGRA: red
        shots.submit("good", img)
        img[:] = 0                                        # the caller may reuse its buffer
        shots.close()
        files = list((self.tmp / "caps" / "good").glob("PerfectQTE *.jpg"))
        self.assertEqual(len(files), 1)
        r, g, b = Image.open(files[0]).convert("RGB").getpixel((3, 3))
        self.assertGreater(r, 180)
        self.assertLess(max(g, b), 30)
        self.assertEqual(shots.saved, 1)
        self.assertIsNone(shots.error)

    def test_write_error_is_reported_not_raised(self):
        shots = Screenshots(self.tmp / "caps", ["bad"])
        with patch("qte_screenshots.save_capture", side_effect=OSError("disque plein")):
            shots.submit("bad", np.zeros((2, 2, 4), np.uint8))
            shots.close()
        self.assertIsInstance(shots.error, OSError)

    def test_folder_text_checks(self):
        for text in ("", "   ", "relative\\folder"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check_folder(text)
        with patch.dict(os.environ, {"QTE_TEST_DIR": str(self.tmp)}):
            self.assertEqual(check_folder('"%QTE_TEST_DIR%\\a\\b"', create=True), self.tmp / "a" / "b")
        self.assertTrue((self.tmp / "a" / "b").is_dir())
        with self.assertRaises(ValueError):
            Screenshots(self.tmp, ["perfect"])

    def test_folder_is_remembered(self):
        self.assertTrue(str(qte_screenshots.default_folder()).endswith("PerfectQTE"))
        qte_screenshots.remember_folder(self.tmp / "mes captures")
        self.assertEqual(qte_screenshots.default_folder(), self.tmp / "mes captures")


class FakeCapture:
    def __init__(self, method="auto"):
        self.monitors = [{}, {"left": 0, "top": 0, "width": 8, "height": 6}]
        self.grabs = []

    def method_for(self, box):
        return "fake"

    def grab(self, box):
        self.grabs.append(box)
        return np.full((box.get("height", 4), box.get("width", 4), 4), 50, np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class WorkerScreenshotTests(TempDirTest):
    def test_whole_screen_saved_when_verdict_becomes_good(self):
        args = live.build_parser().parse_args(["--fps", "0", "--no-boost", "--screenshot-on", "good",
                                               "--screenshot-dir", str(self.tmp / "caps")])
        # the last frame stops the worker before being decided
        verdicts = [[1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 0, 1], [1, 0, 0]]

        def classify(img):
            probs = np.array(verdicts.pop(0), float)
            if not verdicts:
                worker.running = False
            return probs

        cap = FakeCapture()
        with patch("qte_screenshots.MIN_GAP_S", 0.0), patch("live.ScreenCapture", return_value=cap), \
             patch("live.capture_box", return_value={"left": 3, "top": 2, "width": 2, "height": 2}):
            worker = live.Worker(args, classify)
            worker.run()
        self.assertIsNone(worker.error)
        full = {"left": 0, "top": 0, "width": 8, "height": 6}
        self.assertEqual(cap.grabs.count(full), 2)       # two passages through good
        files = sorted((self.tmp / "caps" / "good").glob("*.jpg"))
        self.assertEqual(len(files), 2)
        self.assertEqual(Image.open(files[0]).size, (8, 6))
        self.assertFalse((self.tmp / "caps" / "bad").exists())

    def test_configure_applies_live_and_rejects_bad_folder(self):
        args = live.build_parser().parse_args(["--screenshot-dir", str(self.tmp / "caps")])
        worker = live.Worker(args, object())
        self.addCleanup(worker.stop)
        worker.configure({"screenshot_on": ["bad", "good"], "screenshot_dir": str(self.tmp / "other")})
        self.assertEqual(worker.args.screenshot_on, ["bad", "good"])
        self.assertEqual(worker.shots.folder, self.tmp / "other")
        with self.assertRaises(ValueError):
            worker.configure({"screenshot_dir": "relatif"})
        self.assertEqual(worker.args.screenshot_dir, str(self.tmp / "other"))


class SettingsWindowTests(TempDirTest):
    def setUp(self):
        super().setUp()
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        real_toplevel = tk.Toplevel

        def hidden_window(parent):
            window = real_toplevel(parent)
            window.withdraw()
            return window

        screens = [(1, {"width": 1920, "height": 1080, "is_primary": True}, Image.new("RGB", (40, 30)))]
        for item in (patch("app.screen_thumbnails", return_value=screens),
                     patch("app.tk.Toplevel", side_effect=hidden_window)):
            item.start()
            self.addCleanup(item.stop)
        import app
        self.app = app
        args = live.build_parser().parse_args(["--screenshot-dir", str(self.tmp / "caps")])
        self.worker = live.Worker(args, object())
        self.addCleanup(self.worker.stop)
        self.panel = app.ask_settings(parent=self.root, worker=self.worker)
        frames = [w for w in self.panel.winfo_children() if isinstance(w, ttk.LabelFrame)]
        self.shots = frames[1]
        self.boxes = [w for w in self.shots.winfo_children()[1].winfo_children()
                      if isinstance(w, ttk.Checkbutton)]
        self.entry = next(w for w in self.shots.winfo_children() if isinstance(w, ttk.Entry))

    def set_folder(self, text):
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self.panel.attributes("-alpha", 0)
        self.panel.deiconify()
        self.entry.focus_force()
        self.root.update()
        self.entry.event_generate("<Return>")
        self.root.update()

    def test_boxes_and_folder_apply_immediately_and_are_remembered(self):
        self.assertEqual(self.entry.get(), str(self.tmp / "caps"))
        self.boxes[0].invoke()                            # good
        self.boxes[2].invoke()                            # bad
        self.assertEqual(self.worker.args.screenshot_on, ["bad", "good"])
        self.set_folder(str(self.tmp / "nouveau"))
        self.assertEqual(self.worker.shots.folder, self.tmp / "nouveau")
        self.assertTrue((self.tmp / "nouveau").is_dir())
        self.assertEqual(qte_screenshots.default_folder(), self.tmp / "nouveau")
        self.panel.destroy()
        panel = self.app.ask_settings(parent=self.root, worker=self.worker)
        shots = [w for w in panel.winfo_children() if isinstance(w, ttk.LabelFrame)][1]
        boxes = [w for w in shots.winfo_children()[1].winfo_children() if isinstance(w, ttk.Checkbutton)]
        self.assertEqual([b.instate(["selected"]) for b in boxes], [True, False, True])

    def test_browse_button_sets_the_folder(self):
        browse = next(w for w in self.shots.winfo_children() if isinstance(w, ttk.Button))
        with patch("app.filedialog.askdirectory", return_value=str(self.tmp / "choisi").replace("\\", "/")):
            browse.invoke()
        self.assertEqual(self.entry.get(), str(self.tmp / "choisi"))
        self.assertEqual(self.worker.shots.folder, self.tmp / "choisi")
        with patch("app.filedialog.askdirectory", return_value=""):  # cancelled
            browse.invoke()
        self.assertEqual(self.worker.shots.folder, self.tmp / "choisi")

    def test_relative_folder_is_refused_and_box_unticked(self):
        self.set_folder("captures")
        self.assertEqual(self.worker.shots.folder, self.tmp / "caps")
        self.boxes[1].invoke()
        self.assertEqual(self.worker.args.screenshot_on, [])
        self.assertFalse(self.boxes[1].instate(["selected"]))


if __name__ == "__main__":
    unittest.main()
