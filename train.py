"""Train the QTE classifier on the images in good/ standard/ bad/.

Usage:
    python train.py                # validation run (report) + final training on all data
    python train.py --skip-val     # only the final training
    python train.py --epochs 40

Produces model.pt, used by live.py.
"""
import argparse
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import qte_common
from qte_common import CLASSES, build_model, crop_size_for, preprocess

ROOT = Path(__file__).resolve().parent
def cache_path():
    return ROOT / f"cache_crops_{qte_common.INPUT_SIZE}.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- data
STILL = re.compile(r"^(.*?)\.?(\d\d)_(\d\d)_(\d\d)_(\d\d)\.Still")
VIDEO_SPAN = 1e6  # seconds reserved per source video on the common time axis


def timecode(path: Path) -> float:
    """Seconds in the source video, parsed from names like '...00_13_38_21.Still1824.jpg'.
    Falls back to file modification time for other names."""
    m = STILL.search(path.name)
    if not m:
        return path.stat().st_mtime
    h, mi, se, fr = map(int, m.groups()[1:])
    return h * 3600 + mi * 60 + se + fr / 100.0


def timeline(paths) -> list:
    """Timecodes made unique across videos: each video (file-name prefix, e.g. the recording
    date) gets its own range, so stills of two videos with the same timecode are not taken
    for one sequence by group_ids."""
    videos = sorted({m.group(1) for m in map(STILL.search, (p.name for p in paths)) if m})
    offset = {v: (i + 1) * VIDEO_SPAN for i, v in enumerate(videos)}
    out = []
    for p in paths:
        m = STILL.search(p.name)
        out.append(timecode(p) + (offset[m.group(1)] if m else 0.0))
    return out


def resize_crop(img: Image.Image, box) -> torch.Tensor:
    c = torch.from_numpy(np.array(img.crop(box).convert("RGB"))).permute(2, 0, 1)[None]
    s = qte_common.INPUT_SIZE
    x = F.interpolate(c.float(), size=(s, s), mode="bilinear",
                      antialias=True, align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8)[0]


def list_files():
    files = []
    for ci, cname in enumerate(CLASSES):
        for p in sorted((ROOT / cname).glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                files.append((p, ci))
    return files


def load_dataset(rebuild: bool = False):
    """Returns dict with real crops, labels, timecodes, and background negatives."""
    files = list_files()
    # Size and modification time too: an image corrected in place must rebuild the cache.
    sig = sorted((p.name, ci, p.stat().st_size, p.stat().st_mtime_ns) for p, ci in files)
    if cache_path().exists() and not rebuild:
        d = torch.load(cache_path())
        if d.get("sig") == sig and "time" in d and d["x"].shape[-1] == qte_common.INPUT_SIZE:
            return d
    print(f"Building crop cache from {len(files)} images...")
    rng = random.Random(0)
    xs, ys, bg = [], [], []
    t0 = time.time()
    for i, (p, ci) in enumerate(files):
        img = Image.open(p)
        W, H = img.size
        s = crop_size_for(H)
        cx, cy = W // 2, H // 2
        xs.append(resize_crop(img, (cx - s // 2, cy - s // 2, cx - s // 2 + s, cy - s // 2 + s)))
        ys.append(ci)
        # one "no skill check" negative per image: a crop far from the centre
        while True:
            x0 = rng.randint(0, W - s)
            y0 = rng.randint(0, H - s)
            if abs(x0 + s / 2 - cx) > 1.3 * s or abs(y0 + s / 2 - cy) > 1.3 * s:
                break
        bg.append(resize_crop(img, (x0, y0, x0 + s, y0 + s)))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{len(files)}  ({time.time() - t0:.0f}s)")
    d = {"x": torch.stack(xs), "y": torch.tensor(ys), "time": torch.tensor(timeline([p for p, _ in files]), dtype=torch.float64),
         "bg": torch.stack(bg), "sig": sig}
    torch.save(d, cache_path())
    return d


def video_ids(times: torch.Tensor) -> torch.Tensor:
    """Source video of each image (from timeline()). Images without a video timecode are
    attached to the largest video so a lone file never weighs as much as a whole video."""
    vid = (times // VIDEO_SPAN).long()
    named = vid[vid < 1000]
    if len(named):
        vid[vid >= 1000] = torch.mode(named).values
    return vid


def sample_weights(y: torch.Tensor, videos: torch.Tensor = None) -> torch.Tensor:
    """Every class drawn equally often; with videos, every video equally often inside a class
    (a skill-check variant seen in one short video is not drowned by a long one)."""
    if videos is None:
        return (1.0 / torch.bincount(y, minlength=len(CLASSES)).float())[y]
    key = y * 100000 + videos
    _, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse].float()
    for c in range(len(CLASSES)):                    # equal total weight per class
        m = y == c
        if m.any():
            w[m] /= w[m].sum()
    return w


def group_ids(times: torch.Tensor, gap: float = 0.5) -> torch.Tensor:
    """Consecutive frames (same skill check) belong to the same group, so that the
    validation split does not contain near-duplicates of training frames."""
    order = torch.argsort(times)
    gid = torch.empty(len(times), dtype=torch.long)
    g, prev = 0, None
    for i in order.tolist():
        s = times[i].item()
        if prev is not None and s - prev > gap:
            g += 1
        gid[i] = g
        prev = s
    return gid


# --------------------------------------------------------------------------- augment
def augment(x_uint8: torch.Tensor) -> torch.Tensor:
    """Label-preserving GPU augmentation. Rotating/mirroring the whole skill check
    keeps the needle-vs-zone relation intact, so it is a free data multiplier."""
    n = x_uint8.shape[0]
    dev = x_uint8.device
    x = x_uint8.float() / 255.0
    ang = torch.rand(n, device=dev) * 2 * np.pi
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    scale = 1.0 + (torch.rand(n, device=dev) - 0.5) * 0.2          # +-10 %
    tx = (torch.rand(n, device=dev) - 0.5) * 0.10                  # +-5 % shift
    ty = (torch.rand(n, device=dev) - 0.5) * 0.10
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # photometric
    b = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.5
    c = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.5
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b
    sat = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    gray = x.mean(dim=1, keepdim=True)
    x = (x - gray) * sat + gray
    x = x + torch.randn_like(x) * 0.02
    x = (x.clamp(0, 1) * 255.0)
    return preprocess(x.to(torch.uint8))


# --------------------------------------------------------------------------- train
def train(x, y, epochs, bs=96, lr=5e-4, log_every=5, val=None, videos=None):
    model = build_model(pretrained=True).to(DEVICE).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(y) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch,
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler()
    # class-balanced sampling (bad is ~7x more frequent than good/standard)
    w = sample_weights(y, videos)
    x, y, w = x.to(DEVICE), y.to(DEVICE), w.to(DEVICE)
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for _ in range(steps_per_epoch):
            idx = torch.multinomial(w, bs, replacement=True)
            xb = augment(x[idx]).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = F.cross_entropy(model(xb), y[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * bs
            n += bs
        if ep % log_every == 0 or ep == epochs:
            msg = f"epoch {ep:3d}/{epochs}  loss {tot / n:.4f}  ({time.time() - t0:.1f}s)"
            if val is not None:
                acc, _ = evaluate(model, *val)
                msg += f"  val_acc {acc:.3f}"
            print(msg)
    return model


@torch.inference_mode()
def predict(model, x, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = preprocess(x[i:i + bs].to(DEVICE)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(model(xb).float().softmax(1).cpu())
    return torch.cat(out)


def evaluate(model, x, y):
    p = predict(model, x).argmax(1)
    cm = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for t, q in zip(y.tolist(), p.tolist()):
        cm[t, q] += 1
    return (p == y).float().mean().item(), cm


def print_cm(cm):
    print("            pred: " + "  ".join(f"{c:>8s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        rec = cm[i, i].item() / max(1, cm[i].sum().item())
        print(f"  true {c:>8s}: " + "  ".join(f"{v:8d}" for v in cm[i].tolist()) + f"   recall {rec:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--skip-final", action="store_true",
                    help="validation report only, model.pt is left untouched")
    ap.add_argument("--folds", type=int, default=1,
                    help="1 = single 80/20 validation split, N>1 = N-fold cross-validation")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "model.pt"))
    ap.add_argument("--input-size", type=int, default=qte_common.INPUT_SIZE,
                    help="side of the image fed to the network (crop is resized to this)")
    ap.add_argument("--balance-videos", action=argparse.BooleanOptionalAction, default=True,
                    help="sample every source video equally often within each class (default: on)")
    args = ap.parse_args()
    qte_common.INPUT_SIZE = args.input_size

    torch.manual_seed(0)
    random.seed(0)
    d = load_dataset(args.rebuild_cache)
    x, y, bg = d["x"], d["y"], d["bg"]
    vid = video_ids(d["time"])
    def vids(mask=None):                             # videos of x[mask] followed by bg[mask]
        v = vid if mask is None else vid[mask]
        return torch.cat([v, v]) if args.balance_videos else None
    print(f"Images: " + ", ".join(f"{c}={int((y == i).sum())}" for i, c in enumerate(CLASSES))
          + f"  (+{len(bg)} background crops labelled 'bad')")

    if not args.skip_val:
        names = [f"{CLASSES[ci]}/{p.name}" for p, ci in list_files()]
        gid = group_ids(d["time"])
        groups = gid.unique().tolist()
        random.Random(1).shuffle(groups)
        k = max(2, args.folds)
        n_runs = args.folds if args.folds > 1 else 1
        cm_tot = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
        correct = torch.zeros(len(y), dtype=torch.bool)
        wrong = []
        for f in range(n_runs):
            val_groups = set(groups[f::k] if args.folds > 1 else groups[: len(groups) // 5])
            vmask = torch.tensor([g in val_groups for g in gid.tolist()])
            print(f"\n=== Validation fold {f + 1}/{n_runs}: {int((~vmask).sum())} train / "
                  f"{int(vmask.sum())} val images (split by skill-check sequence) ===")
            xt = torch.cat([x[~vmask], bg[~vmask]])
            yt = torch.cat([y[~vmask], torch.zeros(int((~vmask).sum()), dtype=torch.long)])
            model = train(xt, yt, args.epochs, videos=vids(~vmask))
            probs = predict(model, x[vmask])
            pred = probs.argmax(1)
            vidx = vmask.nonzero().flatten().tolist()
            for j, i in enumerate(vidx):
                cm_tot[y[i], pred[j]] += 1
                correct[i] = bool(pred[j] == y[i])
                if pred[j] != y[i]:
                    wrong.append((names[i], CLASSES[pred[j]], probs[j].max().item()))
            bacc, _ = evaluate(model, bg[vmask], torch.zeros(int(vmask.sum()), dtype=torch.long))
            print(f"fold acc {(pred == y[vmask]).float().mean().item():.4f}   "
                  f"background->bad {bacc:.4f}")
        print("\n=== Validation summary (frames never seen in training) ===")
        print(f"accuracy {cm_tot.trace().item() / cm_tot.sum().item():.4f}")
        print_cm(cm_tot)
        print("Per source video:")
        for v in vid.unique().tolist():
            m = vid == v
            per = ", ".join(f"{c} {int((correct & m & (y == k)).sum())}/{int((m & (y == k)).sum())}"
                            for k, c in enumerate(CLASSES) if (m & (y == k)).any())
            print(f"  video {v}: {correct[m].float().mean().item():.3f} ({per})")
        if wrong:
            print("Misclassified frames (true folder -> predicted, confidence):")
            for nm, pr, c in sorted(wrong):
                print(f"  {nm} -> {pr} ({c:.2f})")

    if args.skip_final:
        return
    print("\n=== Final training on all data ===")
    xt = torch.cat([x, bg])
    yt = torch.cat([y, torch.zeros(len(bg), dtype=torch.long)])
    model = train(xt, yt, args.epochs, videos=vids())
    acc, cm = evaluate(model, x, y)
    print(f"Training-set accuracy: {acc:.3f}")
    print_cm(cm)
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
                "input_size": args.input_size}, args.out)
    print(f"Saved {args.out}")
    from qte_onnx import export_onnx                 # used by the single-file exe (DirectML / processor)
    print(f"Saved {export_onnx(args.out, Path(args.out).with_suffix('.onnx'))}")


if __name__ == "__main__":
    main()
