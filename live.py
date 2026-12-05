"""Live classifier: watches the centre of a screen and shows OUI / NEUTRE / NON.

    python live.py --list                 # list screens
    python live.py --monitor 1            # 1 = primary screen, 2 = second screen...
    python live.py --monitor 2 --preview  # also show what the AI sees
    python live.py --region 0,0,1280,720  # game in a window: x,y,width,height of the game area
    python live.py --benchmark            # measure speed without UI
    python live.py --capture mss          # force GDI capture (default: dxcam, mss as fallback)
    python live.py --backend torch        # skip TensorRT (default: TensorRT when installed)
    python live.py --backend directml     # graphics card through DirectML (NVIDIA, AMD...)

Window: drag it with the left mouse button, close with Esc or a right click.
Click the window then use +/- (or Up/Down) to change the confidence threshold live.
The big % is the confidence of the displayed answer.
"""
import argparse
import sys
import threading
import time

import numpy as np

from qte_config import APP_DIR, CLASSES, COLORS, LABELS, default_model_path, crop_size_for
from qte_actions import KeyActions
from qte_capture import _MSS, METHODS, ScreenCapture
from qte_priority import raise_process_priority, raise_thread_priority
from qte_screenshots import Screenshots, default_folder

ROOT = APP_DIR
BACKENDS = ("auto", "tensorrt", "torch", "directml", "onnx-cpu")
SHORT = {"tensorrt": "trt", "torch": "torch", "directml": "dml", "onnx-cpu": "cpu"}


def load_classifier(args):
    """auto: TensorRT (or PyTorch) when PyTorch sees an NVIDIA card with CUDA, as in the GPU
    folder; otherwise ONNX Runtime on the fastest of the graphics card (DirectML: NVIDIA, AMD...)
    and the processor, as in the single-file exe. Returns a callable BGRA crop -> probabilities."""
    backend = args.backend
    torch = None
    if backend in ("auto", "tensorrt", "torch"):
        try:
            import torch
        except ImportError:
            if backend != "auto":
                raise
    cuda = torch is not None and torch.cuda.is_available() and not args.cpu
    onnx_file = str(args.model).lower().endswith(".onnx")
    if backend in ("tensorrt", "torch") or (backend == "auto" and cuda and not onnx_file):
        from qte_torch import Classifier
        clf = Classifier(args.model, "cuda" if cuda else "cpu", backend)
        clf.device_name = torch.cuda.get_device_name() if cuda else "processeur"
        return clf
    try:
        from qte_onnx import OnnxClassifier, onnx_model_for
        import onnxruntime  # noqa: F401
    except ImportError:
        if backend != "auto" or torch is None:
            raise
        from qte_torch import Classifier            # no ONNX Runtime: PyTorch on the processor
        clf = Classifier(args.model, "cpu", "torch")
        clf.device_name = "processeur"
        return clf
    return OnnxClassifier(onnx_model_for(args.model), "onnx-cpu" if args.cpu else backend)


def describe(clf):
    return f"{clf.backend} on {getattr(clf, 'device_name', '?')}"


def capture_box(args, sct):
    if args.region:
        x, y, w, h = (int(v) for v in args.region.split(","))
    else:
        m = sct.monitors[args.monitor]
        x, y, w, h = m["left"], m["top"], m["width"], m["height"]
    s = args.crop or crop_size_for(h)
    cx, cy = x + w // 2 + args.dx, y + h // 2 + args.dy
    return {"left": cx - s // 2, "top": cy - s // 2, "width": s, "height": s}


def screen_box(args, sct):
    """The whole game area (screen, or --region): what a screenshot contains."""
    if args.region:
        x, y, w, h = (int(v) for v in args.region.split(","))
        return {"left": x, "top": y, "width": w, "height": h}
    m = sct.monitors[args.monitor]
    return {"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}


class Worker(threading.Thread):
    """Grabs the screen and classifies as fast as possible, publishing the latest result."""

    def __init__(self, args, clf):
        super().__init__(daemon=True)
        self.args, self.clf = args, clf
        self.lock = threading.Lock()
        self.result = ("bad", 1.0, np.array([1.0, 0, 0]), 0.0, None)  # class, conf, probs, fps, crop
        self.running = True
        self.error = None
        self.capture_revision = 0
        self.capture_method = "..."
        self.actions = KeyActions({"good": args.key_good, "standard": args.key_standard,
                                   "bad": args.key_bad}, args.cooldown_ms, args.good_percent,
                                  args.good_delay_ms)
        self.shots = Screenshots(args.screenshot_dir, args.screenshot_on)

    def configure(self, settings):
        if "seuil" in settings and not 0.34 <= settings["seuil"] <= 0.99:
            raise ValueError("La confiance doit être comprise entre 34 et 99 %.")
        if "monitor" in settings and settings["monitor"] < 1:
            raise ValueError("Choisir un écran physique.")
        with self.lock:
            if not self.running:
                raise ValueError("L'outil est arrêté.")
            if "screenshot_on" in settings or "screenshot_dir" in settings:
                self.shots.configure(settings.get("screenshot_dir"), settings.get("screenshot_on"))
                self.args.screenshot_dir = str(self.shots.folder)
                self.args.screenshot_on = sorted(self.shots.verdicts, key=CLASSES.index)
            self.actions.configure(settings.get("keys"), settings.get("cooldown_ms"),
                                   settings.get("good_percent"), settings.get("good_delay_ms"))
            if "monitor" in settings and settings["monitor"] != self.args.monitor:
                self.actions.release_held()
                self.args.monitor = settings["monitor"]
                self.args.region = None
                self.capture_revision += 1
            for name in ("seuil", "preview", "cooldown_ms", "good_percent", "good_delay_ms"):
                if name in settings:
                    setattr(self.args, name, settings[name])
            if "keys" in settings:
                for verdict, key in settings["keys"].items():
                    setattr(self.args, f"key_{verdict}", key)

    def stop(self):
        with self.lock:
            self.running = False
            try:
                self.actions.close()
            except Exception as exc:
                self.error = self.error or exc
        self.shots.close()

    def screenshot(self, cap, verdict):
        """Whole screen right after the frame that changed the verdict (dxcam: the next frame,
        a few ms later; GDI when the screen has not changed meanwhile)."""
        box = screen_box(self.args, cap)
        try:
            img = cap.grab(box)
            if img is None:
                img = np.asarray(cap.sct.grab(box))
        except Exception as exc:                     # a missed screenshot must not stop the tool
            self.shots.error = exc
            return
        self.shots.submit(verdict, img)

    def decide(self, probs):
        """Conservative rule: a positive answer is only shown when the model is sure of it.
        OUI    if P(good) >= seuil
        NEUTRE if P(good) + P(standard) >= seuil   (sure to be at least in the success zone)
        NON    otherwise
        Returns (class, confidence of the displayed answer)."""
        p_bad, p_std, p_good = (float(v) for v in probs)
        s = self.args.seuil
        if p_good >= s:
            return "good", p_good
        if p_good + p_std >= s:
            return "standard", p_good + p_std
        return "bad", p_bad

    def run(self):
        try:
            if not self.args.no_boost:
                raise_thread_priority()
            with ScreenCapture(self.args.capture) as cap:
                box = None
                n, t0, fps = 0, time.perf_counter(), 0.0
                period = 1.0 / self.args.fps if self.args.fps > 0 else 0.0
                next_t = time.perf_counter()
                last = None                  # (box, revision, probs, img) of the latest analysed frame
                while self.running:
                    with self.lock:
                        if not self.running:
                            break
                        previous_box, box = box, capture_box(self.args, cap)
                        revision = self.capture_revision
                    if box != previous_box:
                        self.capture_method = cap.method_for(box)
                        print(f"Capturing {box} ({self.capture_method})")
                    img = cap.grab(box)                                  # H,W,4 BGRA
                    fresh = img is not None
                    if fresh:
                        probs = self.clf(img)
                        n += 1
                    elif last is not None and last[:2] == (box, revision):
                        _, _, probs, img = last  # screen unchanged: the previous analysis still holds
                    else:
                        continue                 # nothing analysed yet for this zone (grab waited)
                    now = time.perf_counter()
                    if now - t0 >= 0.5:
                        fps, n, t0 = n / (now - t0), 0, now
                    with self.lock:
                        if not self.running:
                            break
                        if revision != self.capture_revision:
                            continue
                        # Re-decided even on an unchanged screen: threshold changes and key
                        # repeats after the cooldown keep working.
                        verdict, confidence = self.decide(probs)
                        self.actions.update(verdict)
                        self.result = (verdict, confidence, probs, fps,
                                       img if self.args.preview else None)
                        shoot = self.shots.wants(verdict)
                    if shoot:
                        self.screenshot(cap, verdict)
                    if not fresh:
                        continue                 # grab already waited for the next frame
                    last = (box, revision, probs, img)
                    # frame cap: keeps GPU usage tiny so the game is not disturbed
                    if period:
                        next_t += period
                        delay = next_t - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        else:
                            next_t = time.perf_counter()
        except Exception as e:  # surface errors in the UI thread
            self.error = e
            self.running = False
        finally:
            self.stop()


def run_ui(args, worker):
    import tkinter as tk

    root = tk.Tk()
    root.title("PerfectQTE")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", args.alpha)
    W, H = args.size
    root.geometry(f"{W}x{H + 28 + (120 if args.preview else 0)}+{args.pos[0]}+{args.pos[1]}")
    frame = tk.Frame(root, bg="black", highlightthickness=2, highlightbackground="#444")
    frame.pack(fill="both", expand=True)
    text_h = H
    settings_window = None

    def open_settings():
        nonlocal settings_window
        if settings_window is not None and settings_window.winfo_exists():
            settings_window.deiconify()
            settings_window.lift()
            settings_window.focus_force()
        else:
            from app import ask_settings
            settings_window = ask_settings(parent=root, worker=worker)

    # bottom widgets are packed first so the big label cannot squeeze them out
    tk.Button(frame, text="Réglages…", command=open_settings, takefocus=False).pack(side="bottom", fill="x")
    info = tk.Label(frame, text="", fg="#bbbbbb", bg="black", font=("Consolas", 8))
    info.pack(side="bottom")
    prev = tk.Label(frame, bg="black")
    if args.preview:
        prev.pack(side="bottom")
    conf = tk.Label(frame, text="", fg="white", bg="black", font=("Segoe UI", max(8, text_h // 9)))
    conf.pack(side="bottom")
    label = tk.Label(frame, text="...", fg="white", bg="black",
                     font=("Segoe UI", max(10, text_h // 4), "bold"))
    label.pack(expand=True)

    drag = {}
    root.bind("<ButtonPress-1>", lambda e: (drag.update(x=e.x, y=e.y), root.focus_force()))
    root.bind("<B1-Motion>", lambda e: root.geometry(
        f"+{root.winfo_x() + e.x - drag['x']}+{root.winfo_y() + e.y - drag['y']}"))
    def close(event=None):
        worker.stop()
        root.destroy()

    root.bind("<Escape>", close)
    root.bind("<Button-3>", close)

    def change_seuil(delta):
        worker.configure({"seuil": round(min(0.99, max(0.34, args.seuil + delta)), 2)})
        if settings_window is not None and settings_window.winfo_exists():
            settings_window.seuil_scale.set(args.seuil * 100)
        print(f"seuil = {args.seuil:.0%}")
    for key in ("<plus>", "<KP_Add>", "<Up>"):
        root.bind(key, lambda e: change_seuil(+0.05))
    for key in ("<minus>", "<KP_Subtract>", "<Down>"):
        root.bind(key, lambda e: change_seuil(-0.05))

    state = {"cls": None, "last_info": 0.0, "photo": None, "preview": args.preview}

    def refresh():
        if worker.error:
            label.config(text="ERREUR", bg="#555")
            info.config(text=str(worker.error)[:60])
            print("Worker error:", repr(worker.error))
            return
        with worker.lock:
            cls, c, probs, fps, crop = worker.result
        if args.preview != state["preview"]:
            if args.preview:
                prev.pack(side="bottom", before=conf)
            else:
                prev.pack_forget()
                prev.config(image="")
                state["photo"] = None
            root.geometry(f"{W}x{H + 28 + (120 if args.preview else 0)}")
            state["preview"] = args.preview
        if cls != state["cls"]:
            col = COLORS[cls]
            for w in (frame, label, conf, info, prev):
                w.config(bg=col)
            label.config(text=LABELS[cls])
            state["cls"] = cls
        conf.config(text=f"{c:.0%}")
        now = time.perf_counter()
        if now - state["last_info"] > 0.25:
            engine = SHORT.get(getattr(worker.clf, "backend", ""), "")
            line = (f"{fps:.0f} fps {worker.capture_method}/{engine}  seuil {args.seuil:.0%}  "
                    f"N{probs[0]:.2f} S{probs[1]:.2f} G{probs[2]:.2f}")
            if worker.shots.error is not None:
                line = f"Capture impossible : {worker.shots.error}"[:70]
            elif worker.shots.saved:
                line += f"  captures {worker.shots.saved}"
            info.config(text=line)
            if args.preview and crop is not None:
                from PIL import Image, ImageTk
                im = Image.fromarray(crop[..., [2, 1, 0]]).resize((96, 96))
                state["photo"] = ImageTk.PhotoImage(im)
                prev.config(image=state["photo"])
            state["last_info"] = now
        root.after(15, refresh)  # display only: a faster loop would steal the GIL from the analysis

    refresh()
    root.after(0, open_settings)
    root.mainloop()
    worker.stop()


def boost(args):
    """Priorities and 1 ms timer so the analysis keeps up while the game runs."""
    if args.no_boost:
        return
    applied = raise_process_priority()
    print("Priority: " + (", ".join(applied) if applied else "unchanged"))


def start(args):
    """Load the model and run the overlay window (blocks until it is closed)."""
    boost(args)
    # Hand the GIL back to the analysis thread within 1 ms instead of 5 ms when the UI runs.
    sys.setswitchinterval(0.001)
    clf = load_classifier(args)
    print(f"Model loaded: {describe(clf)}")
    worker = Worker(args, clf)
    worker.start()
    try:
        run_ui(args, worker)
    finally:
        worker.stop()
        worker.join()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(default_model_path()))
    ap.add_argument("--monitor", type=int, default=1, help="screen number (see --list)")
    ap.add_argument("--list", action="store_true", help="list screens and exit")
    ap.add_argument("--region", help="x,y,w,h of the game area (windowed mode)")
    ap.add_argument("--crop", type=int, help="override crop side in pixels")
    ap.add_argument("--dx", type=int, default=0, help="horizontal offset of the crop centre")
    ap.add_argument("--dy", type=int, default=0, help="vertical offset of the crop centre")
    ap.add_argument("--seuil", type=float, default=0.80,
                    help="confidence needed to show OUI / NEUTRE (0.34-0.99). "
                         "Adjustable live with +/- or arrow keys")
    ap.add_argument("--fps", type=float, default=240,
                    help="max analyses per second (0 = unlimited)")
    ap.add_argument("--capture", choices=METHODS, default="auto",
                    help="screen capture: auto = dxcam (fast) with mss as fallback")
    ap.add_argument("--preview", action="store_true", help="show the captured crop")
    ap.add_argument("--key-good", default="", help="key for OUI / good (empty = no action)")
    ap.add_argument("--key-standard", default="", help="key for NEUTRE / standard (empty = no action)")
    ap.add_argument("--key-bad", default="", help="key for NON / bad (empty = no action)")
    ap.add_argument("--cooldown-ms", type=int, default=500, help="minimum delay between any two presses, in ms")
    ap.add_argument("--good-percent", type=int, choices=range(101), default=100, metavar="0-100",
                    help="chance to accept each good passage (0 = wait for standard, 100 = always accept)")
    ap.add_argument("--good-delay-ms", type=int, choices=range(1001), default=0, metavar="0-1000",
                    help="wait between the detection of good and the press of its key, in ms")
    ap.add_argument("--screenshot-on", nargs="*", choices=CLASSES, default=[], metavar="VERDICT",
                    help="save a screenshot of the whole screen when the verdict becomes one of these "
                         "(good standard bad)")
    ap.add_argument("--screenshot-dir", default=str(default_folder()),
                    help="folder of the screenshots (one subfolder per verdict; default: last folder "
                         "chosen, else Pictures\PerfectQTE)")
    ap.add_argument("--pos", type=int, nargs=2, default=(40, 40), help="window position x y")
    ap.add_argument("--size", type=int, nargs=2, default=(220, 110), help="window size w h")
    ap.add_argument("--alpha", type=float, default=0.9, help="window opacity")
    ap.add_argument("--benchmark", action="store_true", help="measure fps for 5 s, no UI")
    ap.add_argument("--backend", choices=BACKENDS, default="auto",
                    help="network engine: auto = TensorRT on NVIDIA when installed, else the fastest "
                         "of DirectML (graphics card) and the processor")
    ap.add_argument("--cpu", action="store_true", help="run the network on the processor")
    ap.add_argument("--no-boost", action="store_true",
                    help="keep normal CPU/GPU priorities (default: raised while running)")
    return ap


def main():
    args = build_parser().parse_args()
    if args.list:
        with _MSS() as sct:
            for i, m in enumerate(sct.monitors):
                print(f"{i}: {m}" + ("   (all screens combined)" if i == 0 else ""))
        return

    if not args.benchmark:
        start(args)
        return

    boost(args)                     # before loading: the start-up timing of the engines needs the 1 ms timer
    clf = load_classifier(args)
    print(f"Model loaded: {describe(clf)}")
    if args.benchmark:
        if not args.no_boost:
            raise_thread_priority()
        with ScreenCapture(args.capture) as cap:
            box = capture_box(args, cap)
            print(f"Capturing {box} ({cap.method_for(box)})")
            warm = 0
            while warm < 20:
                img = cap.grab(box)
                if img is None:
                    continue
                clf(img)
                warm += 1
            n, unchanged, tg, tc, t0 = 0, 0, 0.0, 0.0, time.perf_counter()
            ages = []                               # dxcam: frame age when the verdict is ready
            counts = dict.fromkeys(CLASSES, 0)
            while time.perf_counter() - t0 < 5:
                a = time.perf_counter()
                img = cap.grab(box)
                b = time.perf_counter()
                if img is None:                     # dxcam: no new frame from Windows yet
                    unchanged += 1
                    continue
                p = clf(img)
                c = time.perf_counter()
                tg += b - a
                tc += c - b
                presented = cap.frame_time()
                if presented is not None:
                    ages.append(1000 * (c - presented))
                counts[CLASSES[int(np.argmax(p))]] += 1
                n += 1
            n = max(n, 1)
            line = f"{n / 5:.0f} new frames analysed/s | inference {1000 * tc / n:.2f} ms | "
            if ages:
                line += (f"frame age at verdict: median {np.median(ages):.2f} ms, "
                         f"95% under {np.percentile(ages, 95):.2f} ms")
            else:
                line += f"capture {1000 * tg / n:.2f} ms"
            print(line)
            print("predictions:", counts)

if __name__ == "__main__":
    main()
