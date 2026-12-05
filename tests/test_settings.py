import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

import app
import live


class SettingsTests(unittest.TestCase):
    def setUp(self):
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

        screens = [(i, {"width": 1920, "height": 1080, "is_primary": i == 1},
                    Image.new("RGB", (40, 30))) for i in (1, 2)]
        codes = {"a": (30,), "space": (57,), "enter": (28,), "tab": (15,), "escape": (1,),
                 "left": (75,), "f2": (60,), "left shift": (42,), "backspace": (14,)}
        for item in (patch("app.screen_thumbnails", return_value=screens),
                     patch("app.tk.Toplevel", side_effect=hidden_window),
                     patch("qte_actions.keyboard.key_to_scan_codes", side_effect=codes.__getitem__),
                     patch("qte_actions.keyboard.press"), patch("qte_actions.keyboard.release")):
            item.start()
            self.addCleanup(item.stop)
        args = live.build_parser().parse_args(["--key-good", "a", "--cooldown-ms", "750"])
        self.worker = live.Worker(args, object())
        self.addCleanup(self.worker.stop)
        self.panel = app.ask_settings(parent=self.root, worker=self.worker)
        self.box = next(w for w in self.panel.winfo_children() if isinstance(w, ttk.LabelFrame))
        self.entries = [w for w in self.box.winfo_children() if isinstance(w, ttk.Entry)]
        self.scales = [w for w in self.box.winfo_children() if isinstance(w, ttk.Scale)]
        self.close_button = next(w for w in self.panel.winfo_children() if isinstance(w, ttk.Button))

    def set_entry(self, index, value):
        if index < 3:
            self.entries[index].setvar(self.entries[index].cget("textvariable"), value)
        else:
            self.entries[index].delete(0, "end")
            self.entries[index].insert(0, value)

    def press_key(self, index, keysym):
        self.panel.attributes("-alpha", 0)
        self.panel.deiconify()
        self.entries[index].focus_force()
        self.root.update()
        self.entries[index].event_generate("<KeyPress>", keysym=keysym)
        self.root.update()

    def test_changes_apply_without_any_button(self):
        image_names = self.panel.tk.call("image", "names")
        for screen in self.panel.winfo_children():
            if isinstance(screen, tk.Radiobutton):
                self.assertIn(str(screen.cget("image")), image_names)
        self.assertEqual(self.entries[0].get(), "a")
        self.assertEqual(self.entries[3].get(), "750")
        classifier = self.worker.clf
        self.press_key(0, "space")
        self.press_key(1, "Return")
        self.set_entry(3, "900")
        self.assertTrue(self.panel.winfo_exists())
        self.assertEqual(self.worker.actions.scan_codes, {"good": 57, "standard": 28})
        self.assertEqual(self.worker.args.cooldown_ms, 900)
        self.assertEqual(self.worker.actions.cooldown, 0.9)
        self.assertIs(self.worker.clf, classifier)
        self.assertNotIn("Appliquer", [w.cget("text") for w in self.panel.winfo_children()
                                       if isinstance(w, ttk.Button)])

    def test_close_button_closes_and_resumes(self):
        self.worker.actions.set_paused(True)
        self.close_button.invoke()
        self.assertFalse(self.panel.winfo_exists())
        self.assertFalse(self.worker.actions.paused)
        self.assertTrue(self.worker.running)

    def test_sliders_screen_and_preview_apply_immediately(self):
        self.set_entry(0, "unfinished-key")
        self.scales[0].set(65)
        self.scales[1].set(0)
        self.assertEqual(self.worker.args.seuil, 0.65)
        self.assertEqual(self.worker.actions.good_percent, 0)
        self.assertEqual(self.worker.args.key_good, "a")
        preview = next(w for w in self.box.winfo_children() if isinstance(w, ttk.Checkbutton))
        preview.invoke()
        self.assertTrue(self.worker.args.preview)
        screens = [w for w in self.panel.winfo_children() if isinstance(w, tk.Radiobutton)]
        screens[1].invoke()
        self.assertEqual(self.worker.args.monitor, 2)

    def test_response_delay_slider_applies_in_10_ms_steps(self):
        self.assertEqual(len(self.scales), 3)
        self.scales[2].set(347)
        self.assertEqual(self.worker.args.good_delay_ms, 350)
        self.assertEqual(self.worker.actions.good_delay, 0.35)
        self.scales[2].set(1000)
        self.assertEqual(self.worker.actions.good_delay, 1.0)
        self.panel.destroy()
        panel = app.ask_settings(parent=self.root, worker=self.worker)
        box = next(w for w in panel.winfo_children() if isinstance(w, ttk.LabelFrame))
        scales = [w for w in box.winfo_children() if isinstance(w, ttk.Scale)]
        self.assertEqual(scales[2].get(), 1000)

    def test_invalid_delay_while_typing_keeps_running_delay(self):
        with patch("app.messagebox.showerror") as error:
            for text in ("", "9x", "-5"):
                with self.subTest(text=text):
                    self.set_entry(3, text)
                    self.assertEqual(self.worker.args.cooldown_ms, 750)
                    self.assertEqual(self.worker.actions.cooldown, 0.75)
            error.assert_not_called()
        self.set_entry(3, "0")
        self.assertEqual(self.worker.args.cooldown_ms, 0)
        self.assertTrue(self.panel.winfo_exists())

    def test_focus_pauses_only_actions_and_closing_resumes(self):
        with patch.object(self.panel, "focus_displayof", return_value=self.entries[0]):
            self.panel.event_generate("<FocusIn>")
            self.root.update()
            self.assertTrue(self.worker.actions.paused)
            self.assertTrue(self.worker.running)
        with patch.object(self.panel, "focus_displayof", return_value=None):
            self.panel.event_generate("<FocusOut>")
            self.root.update()
            self.assertFalse(self.worker.actions.paused)
        self.panel.destroy()
        self.assertFalse(self.worker.actions.paused)
        self.assertTrue(self.worker.running)

    def test_reopening_loads_current_values(self):
        self.scales[1].set(25)
        self.press_key(0, "space")
        self.set_entry(3, "320")
        self.panel.destroy()
        panel = app.ask_settings(parent=self.root, worker=self.worker)
        box = next(w for w in panel.winfo_children() if isinstance(w, ttk.LabelFrame))
        entries = [w for w in box.winfo_children() if isinstance(w, ttk.Entry)]
        scales = [w for w in box.winfo_children() if isinstance(w, ttk.Scale)]
        self.assertEqual(entries[0].get(), "space")
        self.assertEqual(entries[3].get(), "320")
        self.assertEqual(scales[1].get(), 25)

    def test_key_press_replaces_field_and_applies_immediately(self):
        self.press_key(0, "space")
        self.assertEqual(self.entries[0].get(), "space")
        self.assertEqual(self.worker.args.key_good, "space")
        self.press_key(0, "a")
        self.assertEqual(self.entries[0].get(), "a")
        self.assertEqual(self.worker.args.key_good, "a")
        self.entries[0].insert("end", "text")
        self.assertEqual(self.entries[0].get(), "a")

    def test_enter_assigns_key_without_applying_invalid_delay(self):
        self.set_entry(3, "invalid-delay")
        with patch("app.messagebox.showerror") as error:
            self.press_key(0, "Return")
            error.assert_not_called()
        self.assertEqual(self.entries[0].get(), "enter")
        self.assertEqual(self.worker.args.key_good, "enter")
        self.assertEqual(self.worker.args.cooldown_ms, 750)
        self.assertTrue(self.panel.winfo_exists())

    def test_special_keys_are_captured_without_moving_focus(self):
        for symbol, expected in (("Tab", "tab"), ("Escape", "escape"), ("Left", "left"),
                                 ("F2", "f2"), ("Shift_L", "left shift"), ("BackSpace", "backspace")):
            with self.subTest(symbol=symbol):
                self.press_key(1, symbol)
                self.assertEqual(self.entries[1].get(), expected)
                self.assertEqual(self.worker.args.key_standard, expected)
                self.assertIs(self.panel.focus_get(), self.entries[1])

    def test_each_cross_clears_and_disables_its_assignment(self):
        self.press_key(1, "space")
        self.press_key(2, "Return")
        clear_buttons = [w for w in self.box.winfo_children() if isinstance(w, ttk.Button)]
        self.assertEqual(len(clear_buttons), 3)
        for index, verdict in enumerate(("good", "standard", "bad")):
            clear_buttons[index].invoke()
            self.assertEqual(self.entries[index].get(), "")
            self.assertEqual(getattr(self.worker.args, f"key_{verdict}"), "")
            self.assertNotIn(verdict, self.worker.actions.scan_codes)


class CapturedKeyTests(unittest.TestCase):
    def test_characters_and_special_key_names(self):
        for symbol, char, expected in (("A", "A", "a"), ("eacute", "é", "é"),
                                       ("plus", "+", "+"), ("space", " ", "space"),
                                       ("Return", "\r", "enter"), ("KP_Enter", "\r", "enter"),
                                       ("KP_Add", "", "+"), ("Prior", "", "page up"),
                                       ("Control_R", "", "right ctrl"),
                                       ("dead_circumflex", "", "^")):
            with self.subTest(symbol=symbol):
                self.assertEqual(app.captured_key(SimpleNamespace(keysym=symbol, char=char)), expected)


if __name__ == "__main__":
    unittest.main()
