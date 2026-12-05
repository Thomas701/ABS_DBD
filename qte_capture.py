"""Screen capture: DXGI Desktop Duplication (dxcam) when available, GDI (mss) otherwise.

dxcam reads the frame composed by Windows directly (about 1 ms for the crop, versus
about 7 ms with GDI) and reports when the screen has not changed since the last grab.
"""
import time

import numpy as np

import mss

_MSS = getattr(mss, "MSS", None) or mss.mss
METHODS = ("auto", "dxcam", "mss")
WAIT_MS = 4         # longest wait for a new frame inside one grab (keeps stop/settings responsive)
POLL_S = 0.001      # fallback when the wait cannot be installed: sleep between two checks


class _WaitingDuplication:
    """Wraps dxcam's IDXGIOutputDuplication so that its AcquireNextFrame(0, ...) waits up to
    WAIT_MS: Windows wakes the thread as soon as a frame is composed, instead of the thread
    polling every ~1.5 ms (Python 3.10 cannot sleep less than 1 ms on Windows)."""

    def __init__(self, inner, timeout_ms=WAIT_MS):
        self._inner = inner
        self._timeout_ms = timeout_ms

    def AcquireNextFrame(self, _timeout_ms, frame_info, resource):
        return self._inner.AcquireNextFrame(self._timeout_ms, frame_info, resource)

    def __getattr__(self, name):                     # ReleaseFrame, Release, ...
        return getattr(self._inner, name)


class DxcamSource:
    """One dxcam camera at a time, on the screen that contains the requested box."""

    def __init__(self):
        import dxcam                                 # optional dependency
        self.dxcam = dxcam
        factory = getattr(dxcam, "__factory")        # the module-level factory lists every output
        self.outputs = []                            # (device, output, left, top, right, bottom)
        for device_idx, outputs in enumerate(factory.outputs):
            for output_idx, output in enumerate(outputs):
                c = output.desc.DesktopCoordinates
                self.outputs.append((device_idx, output_idx, c.left, c.top, c.right, c.bottom))
        if not self.outputs:
            raise RuntimeError("dxcam found no screen")
        self.camera = None
        self.camera_key = None
        self.last_region = None

    def _install_wait(self):
        """True when the next grab blocks until a frame arrives (re-done after dxcam recovers)."""
        dup = getattr(self.camera, "_duplicator", None)
        inner = getattr(dup, "duplicator", None)
        if inner is None or not hasattr(inner, "AcquireNextFrame"):
            return False                             # other dxcam version or backend: poll
        if not isinstance(inner, _WaitingDuplication):
            dup.duplicator = _WaitingDuplication(inner)
        return True

    def locate(self, box):
        """(device, output, left, top) of the screen containing the whole box, or None."""
        x0, y0 = box["left"], box["top"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        for device_idx, output_idx, left, top, right, bottom in self.outputs:
            if left <= x0 and top <= y0 and x1 <= right and y1 <= bottom:
                return device_idx, output_idx, left, top
        return None

    def grab(self, place, box):
        """BGRA crop, or None when the screen has not changed since the previous grab."""
        device_idx, output_idx, left, top = place
        if self.camera_key != (device_idx, output_idx):
            self.close()
            self.camera = self.dxcam.create(device_idx=device_idx, output_idx=output_idx,
                                            output_color="BGRA", processor_backend="numpy")
            self.camera_key = (device_idx, output_idx)
            self.last_region = None
        x, y = box["left"] - left, box["top"] - top
        region = (x, y, x + box["width"], y + box["height"])
        waits = self._install_wait()
        frame = self.camera.grab(region=region)
        if frame is None:
            if not waits:
                time.sleep(POLL_S)
            return None
        # A pointer-only update (mouse moved, image identical: the pointer is not captured) would
        # cost a useless analysis and could delay the next real frame.
        if (region == self.last_region
                and getattr(self.camera._duplicator, "accumulated_frames", 1) == 0):
            return None
        self.last_region = region
        return frame

    def close(self):
        if self.camera is not None:
            self.camera.release()
        self.camera = self.camera_key = self.last_region = None


class ScreenCapture:
    """grab(box) -> H,W,4 BGRA uint8 array, or None if the screen is unchanged (dxcam only).
    A None result has already waited for a new frame (a few ms at most), so callers can retry
    immediately.

    method: "auto" uses dxcam and falls back to mss if it is missing or fails,
            "dxcam" requires dxcam, "mss" always uses GDI."""

    def __init__(self, method="auto"):
        if method not in METHODS:
            raise ValueError(f"Méthode de capture inconnue : {method}")
        self.sct = _MSS()
        self.dx = None
        if method != "mss":
            try:
                self.dx = DxcamSource()
            except Exception as exc:
                if method == "dxcam":
                    self.sct.close()
                    raise
                print(f"dxcam unavailable ({exc!r}), using GDI capture (mss)")

    @property
    def monitors(self):
        return self.sct.monitors

    def frame_time(self):
        """time.perf_counter() value at which Windows presented the last dxcam frame, or None.
        (Both use the performance counter, so the difference is the age of the frame.)"""
        dup = getattr(getattr(self.dx, "camera", None), "_duplicator", None)
        ticks = getattr(dup, "latest_frame_ticks", 0)
        freq = getattr(dup, "performance_frequency", 0)
        return ticks / freq if ticks and freq else None

    def method_for(self, box):
        return "dxcam" if self.dx is not None and self.dx.locate(box) else "mss"

    def grab(self, box):
        place = self.dx.locate(box) if self.dx is not None else None
        if place is not None:
            try:
                return self.dx.grab(place, box)
            except Exception as exc:                 # driver/session problem: keep running on GDI
                print(f"dxcam error ({exc!r}), switching to GDI capture (mss)")
                try:
                    self.dx.close()
                finally:
                    self.dx = None
        return np.asarray(self.sct.grab(box))

    def close(self):
        try:
            if self.dx is not None:
                self.dx.close()
        finally:
            self.dx = None
            self.sct.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
