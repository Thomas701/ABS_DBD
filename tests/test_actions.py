import unittest
from unittest.mock import Mock, patch

from qte_actions import KeyActions


class KeyActionsTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.released = []
        self.timers = []
        self.now = 0.0
        self.codes = {"a": (30,), "space": (57,), "enter": (28,)}
        patches = (
            patch("qte_actions.keyboard.key_to_scan_codes", side_effect=self.codes.__getitem__),
            patch("qte_actions.keyboard.press", side_effect=self.sent.append),
            patch("qte_actions.keyboard.release", side_effect=self.released.append),
            patch("qte_actions.time.monotonic", side_effect=lambda: self.now),
            patch("qte_actions.threading.Timer", side_effect=self.make_timer),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def make_timer(self, interval, function):
        timer = Mock(interval=interval, function=function)
        self.timers.append(timer)
        return timer

    def finish_press(self, at=0.0):
        self.now = at
        self.timers[-1].function()

    def test_empty_keys_never_press(self):
        actions = KeyActions({"good": "", "standard": "  ", "bad": ""}, cooldown_ms=0)
        for verdict in ("good", "standard", "bad"):
            actions.update(verdict)
        self.assertEqual(self.sent, [])

    def test_each_verdict_uses_its_key(self):
        actions = KeyActions({"good": " a ", "standard": "space", "bad": "enter"}, cooldown_ms=0)
        for verdict in ("good", "standard", "bad"):
            actions.update(verdict)
            self.finish_press()
        self.assertEqual(self.sent, [30, 57, 28])
        self.assertEqual(self.released, self.sent)

    def test_cooldown_is_shared_even_when_verdict_changes(self):
        actions = KeyActions({"good": "a", "standard": "space", "bad": "enter"}, cooldown_ms=500)
        actions.update("good")
        self.finish_press(at=0.125)
        self.now = 0.624
        actions.update("standard")
        self.now = 0.625
        actions.update("bad")
        self.assertEqual(self.sent, [30, 28])

    def test_cooldown_starts_after_press_finishes(self):
        def release(code):
            self.released.append(code)
            self.now += 0.125

        actions = KeyActions({"good": "a"}, cooldown_ms=500)
        with patch("qte_actions.keyboard.release", side_effect=release):
            actions.update("good")
            self.finish_press(at=0.125)
            self.now = 0.749
            actions.update("good")
            self.assertEqual(self.sent, [30])
            self.now = 0.750
            actions.update("good")
        self.assertEqual(self.sent, [30, 30])

    def test_empty_verdict_does_not_consume_cooldown(self):
        actions = KeyActions({"good": "", "standard": "space"}, cooldown_ms=500)
        actions.update("good")
        actions.update("standard")
        self.assertEqual(self.sent, [57])

    def test_zero_percent_waits_for_standard_without_remapping_good(self):
        actions = KeyActions({"good": "a", "standard": "space", "bad": "enter"},
                             cooldown_ms=0, good_percent=0)
        with patch("qte_actions.random.random", return_value=0):
            actions.update("good")
            actions.update("good")
            self.assertEqual(self.sent, [])
            actions.update("standard")
            self.finish_press()
            actions.update("bad")
        self.assertEqual(self.sent, [57, 28])

    def test_hundred_percent_accepts_repeated_good_after_cooldown(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=500, good_percent=100)
        with patch("qte_actions.random.random", return_value=0.99999):
            actions.update("good")
            self.finish_press(at=0.125)
            self.now = 0.625
            actions.update("good")
        self.assertEqual(self.sent, [30, 30])

    def test_intermediate_preference_draws_once_per_good_passage(self):
        actions = KeyActions({"good": "a", "standard": "space"}, cooldown_ms=0, good_percent=25)
        with patch("qte_actions.random.random", side_effect=[0.8, 0.1]) as draw:
            for _ in range(100):
                actions.update("good")
            self.assertEqual(self.sent, [])
            self.assertEqual(draw.call_count, 1)
            actions.update("standard")
            self.finish_press()
            actions.update("good")
            self.assertEqual(draw.call_count, 2)
        self.assertEqual(self.sent, [57, 30])

    def test_invalid_key_or_settings_are_rejected(self):
        for keys, delay, percent in (({"good": "unknown"}, 500, 100),
                                     ({}, -1, 100), ({}, 500, -1), ({}, 500, 101)):
            with self.subTest(keys=keys, delay=delay, percent=percent):
                with self.assertRaises(ValueError):
                    KeyActions(keys, delay, percent)

    def test_failed_press_still_attempts_release(self):
        actions = KeyActions({"good": "a"})
        with patch("qte_actions.keyboard.press", side_effect=OSError("failed")):
            with self.assertRaises(OSError):
                actions.update("good")
        self.assertEqual(self.released, [30])
        self.assertIsNone(actions.held_code)

    def test_press_is_immediate_and_release_is_scheduled(self):
        actions = KeyActions({"good": "a"})
        actions.update("good")
        self.assertEqual(self.sent, [30])
        self.assertEqual(self.released, [])
        self.assertEqual(self.now, 0.0)
        timer = self.timers[-1]
        self.assertTrue(timer.daemon)
        self.assertGreaterEqual(timer.interval, 0.060)
        self.assertLessEqual(timer.interval, 0.140)
        timer.start.assert_called_once()
        self.finish_press(at=0.1)
        self.assertEqual(self.released, [30])

    def test_hold_duration_varies_without_overlapping_keys(self):
        actions = KeyActions({"good": "a", "standard": "space"}, cooldown_ms=0)
        with patch("qte_actions.random.triangular", side_effect=[0.060, 0.140]):
            actions.update("good")
            self.now = 0.05
            actions.update("standard")
            self.assertEqual(self.sent, [30])
            self.finish_press(at=0.060)
            actions.update("standard")
        self.assertEqual(self.sent, [30, 57])
        self.assertEqual([timer.interval for timer in self.timers], [0.060, 0.140])

    def test_close_releases_and_cancels_pending_key(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=0)
        actions.update("good")
        timer = self.timers[-1]
        actions.close()
        timer.cancel.assert_called_once()
        self.assertEqual(self.released, [30])
        actions.close()
        timer.function()
        actions.update("good")
        self.assertEqual(self.released, [30])
        self.assertEqual(self.sent, [30])

    def test_timer_start_failure_releases_key(self):
        actions = KeyActions({"good": "a"})
        with patch("qte_actions.threading.Timer") as timer:
            timer.return_value.start.side_effect = RuntimeError("cannot start")
            with self.assertRaises(RuntimeError):
                actions.update("good")
        self.assertEqual(self.sent, [30])
        self.assertEqual(self.released, [30])
        self.assertIsNone(actions.held_code)

    def test_release_error_is_reported_and_close_retries(self):
        actions = KeyActions({"good": "a"})
        actions.update("good")
        error = OSError("cannot release")
        with patch("qte_actions.keyboard.release", side_effect=error):
            self.finish_press(at=0.1)
        self.assertIs(actions.error, error)
        with self.assertRaises(OSError):
            actions.update("good")
        actions.close()
        self.assertEqual(self.released, [30])
        self.assertIsNone(actions.held_code)

    def test_changing_key_releases_old_key_and_ignores_old_timer(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=0)
        actions.update("good")
        old_timer = self.timers[-1]
        actions.configure(keys={"good": "space"})
        self.assertEqual(self.released, [30])
        old_timer.cancel.assert_called_once()
        actions.update("good")
        old_timer.function()
        self.assertEqual(self.sent, [30, 57])
        self.assertEqual(self.released, [30])
        self.assertEqual(actions.held_code, 57)
        self.finish_press()
        self.assertEqual(self.released, [30, 57])

    def test_reconfiguration_preserves_cooldown(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=500)
        actions.update("good")
        self.finish_press(at=0.125)
        actions.configure(keys={"good": "space"}, cooldown_ms=1000)
        self.now = 1.124
        actions.update("good")
        self.assertEqual(self.sent, [30])
        self.now = 1.125
        actions.update("good")
        self.assertEqual(self.sent, [30, 57])

    def test_preference_changes_during_same_passage_without_redraw(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=0, good_percent=0)
        with patch("qte_actions.random.random", return_value=0.5) as draw:
            actions.update("good")
            self.assertEqual(self.sent, [])
            actions.configure(good_percent=100)
            actions.update("good")
            self.assertEqual(self.sent, [30])
            self.finish_press()
            actions.configure(good_percent=0)
            actions.update("good")
            self.assertEqual(self.sent, [30])
            draw.assert_called_once()

    def test_invalid_configuration_leaves_previous_settings_and_hold_intact(self):
        actions = KeyActions({"good": "a"})
        actions.update("good")
        with self.assertRaises(ValueError):
            actions.configure(keys={"good": "unknown"}, cooldown_ms=1000, good_percent=0)
        self.assertEqual(actions.scan_codes, {"good": 30})
        self.assertEqual(actions.cooldown, 0.5)
        self.assertEqual(actions.good_percent, 100)
        self.assertEqual(actions.held_code, 30)
        self.assertEqual(self.released, [])

    def test_good_delay_presses_after_delay_even_if_verdict_changed(self):
        actions = KeyActions({"good": "a", "standard": "space"}, cooldown_ms=0, good_delay_ms=300)
        actions.update("good")
        self.assertEqual(self.sent, [])
        pending = self.timers[-1]
        self.assertEqual(pending.interval, 0.3)
        self.assertTrue(pending.daemon)
        pending.start.assert_called_once()
        actions.update("good")
        actions.update("standard")                   # nothing else while the good press waits
        self.assertEqual(len(self.timers), 1)
        self.assertEqual(self.sent, [])
        pending.function()
        self.assertEqual(self.sent, [30])
        self.finish_press(at=0.4)
        self.assertEqual(self.released, [30])
        actions.update("standard")
        self.assertEqual(self.sent, [30, 57])

    def test_good_delay_does_not_apply_to_other_verdicts(self):
        actions = KeyActions({"standard": "space", "bad": "enter"}, cooldown_ms=0, good_delay_ms=500)
        actions.update("standard")
        self.assertEqual(self.sent, [57])
        self.finish_press()
        actions.update("bad")
        self.assertEqual(self.sent, [57, 28])

    def test_cooldown_after_delayed_press_starts_at_release(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=500, good_delay_ms=200)
        actions.update("good")
        self.now = 0.2
        self.timers[-1].function()
        self.finish_press(at=0.3)
        self.now = 0.799
        actions.update("good")
        self.assertEqual(len(self.timers), 2)
        self.now = 0.8
        actions.update("good")
        self.assertEqual(len(self.timers), 3)
        self.assertEqual(self.timers[-1].interval, 0.2)

    def test_pause_key_change_and_close_cancel_waiting_good_press(self):
        for action in ("pause", "keys", "close"):
            with self.subTest(action=action):
                self.sent.clear()
                actions = KeyActions({"good": "a"}, cooldown_ms=0, good_delay_ms=100)
                actions.update("good")
                pending = self.timers[-1]
                if action == "pause":
                    actions.set_paused(True)
                elif action == "keys":
                    actions.configure(keys={"good": "space"})
                else:
                    actions.close()
                pending.cancel.assert_called_once()
                pending.function()
                self.assertEqual(self.sent, [])
                self.assertIsNone(actions.pending)

    def test_good_delay_is_validated_and_changes_live(self):
        for value in (-1, 1001):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    KeyActions({}, good_delay_ms=value)
        actions = KeyActions({"good": "a"}, cooldown_ms=0)
        actions.configure(good_delay_ms=1000)
        actions.update("good")
        self.assertEqual(self.sent, [])
        self.assertEqual(self.timers[-1].interval, 1.0)

    def test_pause_releases_key_and_resume_keeps_cooldown(self):
        actions = KeyActions({"good": "a"}, cooldown_ms=500)
        actions.update("good")
        self.now = 0.125
        actions.set_paused(True)
        self.assertEqual(self.released, [30])
        actions.update("good")
        self.assertEqual(self.sent, [30])
        actions.set_paused(False)
        self.now = 0.624
        actions.update("good")
        self.assertEqual(self.sent, [30])
        self.now = 0.625
        actions.update("good")
        self.assertEqual(self.sent, [30, 30])


if __name__ == "__main__":
    unittest.main()
