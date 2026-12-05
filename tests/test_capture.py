import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import qte_capture


class FakeDx:
    def __init__(self, fail=False):
        self.fail = fail
        self.closed = False

    def locate(self, box):
        return (0, 0, 0, 0) if box["left"] < 100 else None   # boxes beyond x=100 span two screens

    def grab(self, place, box):
        if self.fail:
            raise OSError("duplication lost")
        return np.ones((2, 2, 4), np.uint8)

    def close(self):
        self.closed = True


class ScreenCaptureTests(unittest.TestCase):
    def setUp(self):
        self.sct = MagicMock()
        self.sct.grab.return_value = np.zeros((2, 2, 4), np.uint8)
        patcher = patch("qte_capture._MSS", return_value=self.sct)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.box = {"left": 0, "top": 0, "width": 2, "height": 2}

    def test_auto_uses_dxcam_and_mss_for_boxes_outside_one_screen(self):
        with patch("qte_capture.DxcamSource", FakeDx):
            cap = qte_capture.ScreenCapture("auto")
        self.assertEqual(cap.method_for(self.box), "dxcam")
        self.assertEqual(cap.grab(self.box).max(), 1)
        wide = dict(self.box, left=500)
        self.assertEqual(cap.method_for(wide), "mss")
        self.assertEqual(cap.grab(wide).max(), 0)
        self.assertIsNotNone(cap.dx)

    def test_auto_falls_back_to_mss_when_dxcam_is_missing(self):
        with patch("qte_capture.DxcamSource", side_effect=ImportError("no dxcam")):
            cap = qte_capture.ScreenCapture("auto")
        self.assertEqual(cap.method_for(self.box), "mss")
        self.assertEqual(cap.grab(self.box).max(), 0)

    def test_forced_dxcam_raises_when_missing(self):
        with patch("qte_capture.DxcamSource", side_effect=ImportError("no dxcam")):
            with self.assertRaises(ImportError):
                qte_capture.ScreenCapture("dxcam")

    def test_forced_mss_never_uses_dxcam(self):
        with patch("qte_capture.DxcamSource") as dx:
            cap = qte_capture.ScreenCapture("mss")
        dx.assert_not_called()
        self.assertEqual(cap.method_for(self.box), "mss")

    def test_runtime_dxcam_error_switches_to_mss(self):
        broken = FakeDx(fail=True)
        with patch("qte_capture.DxcamSource", return_value=broken):
            cap = qte_capture.ScreenCapture("auto")
        self.assertEqual(cap.grab(self.box).max(), 0)
        self.assertTrue(broken.closed)
        self.assertIsNone(cap.dx)
        self.assertEqual(cap.method_for(self.box), "mss")

    def test_locate_finds_the_screen_containing_the_box(self):
        source = qte_capture.DxcamSource.__new__(qte_capture.DxcamSource)
        source.outputs = [(0, 0, 0, 0, 2560, 1440), (0, 1, 2560, 0, 4480, 1080)]
        self.assertEqual(source.locate({"left": 3000, "top": 10, "width": 200, "height": 200}),
                         (0, 1, 2560, 0))
        self.assertIsNone(source.locate({"left": 2500, "top": 10, "width": 200, "height": 200}))


class FakeDuplication:
    def __init__(self):
        self.timeouts = []
        self.released = False

    def AcquireNextFrame(self, timeout_ms, info, resource):
        self.timeouts.append(timeout_ms)

    def Release(self):
        self.released = True


class FakeCamera:
    """dxcam camera: returns scripted frames; accumulated_frames 0 marks a pointer-only update."""

    def __init__(self, script, inner=None):
        self.script = script
        self._duplicator = MagicMock(spec=["duplicator", "accumulated_frames"])
        self._duplicator.duplicator = inner
        self.regions = []

    def grab(self, region):
        self.regions.append(region)
        frame, accumulated = self.script.pop(0)
        self._duplicator.accumulated_frames = accumulated
        return frame


class DxcamSourceTests(unittest.TestCase):
    def make_source(self, camera):
        source = qte_capture.DxcamSource.__new__(qte_capture.DxcamSource)
        source.outputs = [(0, 0, 0, 0, 2560, 1440)]
        source.dxcam = MagicMock()
        source.dxcam.create.return_value = camera
        source.camera = source.camera_key = source.last_region = None
        return source

    def test_waiting_duplication_forces_timeout_and_forwards_the_rest(self):
        inner = FakeDuplication()
        wrapped = qte_capture._WaitingDuplication(inner)
        wrapped.AcquireNextFrame(0, "info", "resource")
        self.assertEqual(inner.timeouts, [qte_capture.WAIT_MS])
        wrapped.Release()
        self.assertTrue(inner.released)

    def test_grab_waits_in_windows_and_skips_pointer_only_updates(self):
        frame = np.ones((2, 2, 4), np.uint8)
        inner = FakeDuplication()
        camera = FakeCamera([(frame, 0), (frame, 0), (None, 0), (frame, 1)], inner)
        source = self.make_source(camera)
        box = {"left": 10, "top": 20, "width": 2, "height": 2}
        place = source.locate(box)
        with patch("qte_capture.time.sleep") as sleep:
            self.assertIs(source.grab(place, box), frame)     # first frame of a zone is always kept
            self.assertIsNone(source.grab(place, box))        # mouse moved only: no new analysis
            self.assertIsNone(source.grab(place, box))        # timeout: no new frame
            self.assertIs(source.grab(place, box), frame)     # real new frame
            sleep.assert_not_called()                         # waiting happens inside Windows
        self.assertIsInstance(camera._duplicator.duplicator, qte_capture._WaitingDuplication)
        self.assertEqual(camera.regions[0], (10, 20, 12, 22))

    def test_grab_polls_when_the_wait_cannot_be_installed(self):
        camera = FakeCamera([(None, 0)], inner=None)
        source = self.make_source(camera)
        box = {"left": 0, "top": 0, "width": 2, "height": 2}
        with patch("qte_capture.time.sleep") as sleep:
            self.assertIsNone(source.grab(source.locate(box), box))
            sleep.assert_called_once_with(qte_capture.POLL_S)


if __name__ == "__main__":
    unittest.main()
