"""Train the single-frame shuttle heat-map detector on real broadcast frames (TrackNetV3 sample data).

    python scripts/train_shuttle.py --iters 3000

Train = TracknetV3 raw_data (36 clips), test = raw_data2 (10 different clips).
Training uses 160x160 crops (shuttle-centred with jitter, plus random crops = negatives / hard
negatives); the network is fully convolutional so it runs on the whole frame at inference.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from badminton_advisor.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from badminton_advisor.data.tracknet import clips, fetch  # noqa: E402
from badminton_advisor.vision.shuttle import STRIDE, WEIGHTS, ShuttleNet, to_tensor  # noqa: E402

FRAMES = PROCESSED_DIR / "shuttle_frames"
CROP = 160


def extract(split: str, step: int):
    out = FRAMES / split
    meta_f = out / "labels.json"
    if meta_f.exists():
        return json.loads(meta_f.read_text())
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for v, lab in clips(split):
        cap = cv2.VideoCapture(str(v))
        i = 0
        lab = lab.set_index("Frame")
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % step == 0 and i in lab.index:
                r = lab.loc[i]
                if img.shape[1] != 1280:
                    img = cv2.resize(img, (1280, 720))
                p = out / f"{v.stem}_{i:05d}.jpg"
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                vis = int(r["Ball"]) == 1
                meta.append({"path": str(p), "clip": v.stem, "vis": vis,
                             "x": float(r["x"]) * 1280 if vis else -1, "y": float(r["y"]) * 720 if vis else -1})
            i += 1
        cap.release()
    meta_f.write_text(json.dumps(meta))
    return meta


def gaussian_target(h, w, x, y, sigma=1.5):
    if x < 0:
        return np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)).astype(np.float32)


class Sampler:
    def __init__(self, meta, rng):
        self.meta = meta
        self.vis = [m for m in meta if m["vis"]]
        self.rng = rng
        self.cache = {}

    def img(self, p):
        if p not in self.cache:
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
            self.cache[p] = cv2.imread(p)
        return self.cache[p]

    def sample(self):
        rng = self.rng
        if rng.random() < 0.6:
            m = self.vis[rng.integers(len(self.vis))]
            cx = int(m["x"] + rng.integers(-CROP // 2 + 8, CROP // 2 - 8))
            cy = int(m["y"] + rng.integers(-CROP // 2 + 8, CROP // 2 - 8))
        else:
            m = self.meta[rng.integers(len(self.meta))]
            # bias negatives toward the court area (lines, players, net) = hard negatives
            cx = int(rng.integers(200, 1080))
            cy = int(rng.integers(150, 700))
        im = self.img(m["path"])
        x0 = int(np.clip(cx - CROP // 2, 0, 1280 - CROP))
        y0 = int(np.clip(cy - CROP // 2, 0, 720 - CROP))
        crop = im[y0:y0 + CROP, x0:x0 + CROP].copy()
        sx, sy = (m["x"] - x0, m["y"] - y0) if m["vis"] else (-1, -1)
        if not (0 <= sx < CROP and 0 <= sy < CROP):
            sx = sy = -1
        # augmentation: flip, brightness/contrast, mild scale
        if rng.random() < 0.5:
            crop = crop[:, ::-1].copy()
            if sx >= 0:
                sx = CROP - 1 - sx
        a = rng.uniform(0.75, 1.25)
        b = rng.uniform(-25, 25)
        crop = np.clip(crop.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        tgt = gaussian_target(CROP // STRIDE, CROP // STRIDE, (sx - 0.5) / STRIDE if sx >= 0 else -1, (sy - 0.5) / STRIDE)
        return crop, tgt


def focal_loss(logit, tgt, alpha=2, beta=4):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = tgt.ge(0.9).float()
    neg = 1 - pos
    pl = -((1 - p) ** alpha) * torch.log(p) * pos
    nl = -((1 - tgt) ** beta) * (p ** alpha) * torch.log(1 - p) * neg
    npos = pos.sum().clamp(min=1)
    return (pl.sum() + nl.sum()) / npos


def evaluate(net, meta, max_frames=600, tol=10.0, thresh=0.5, seed=0):
    from badminton_advisor.vision.shuttle import ShuttleDetector, classical_detect

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(meta), size=min(max_frames, len(meta)), replace=False)
    det = ShuttleDetector.__new__(ShuttleDetector)
    det.net = net.eval()
    det.method = "shuttlenet"
    res = {"net": [], "classical": []}
    t0 = time.time()
    for i in idx:
        m = meta[i]
        img = cv2.imread(m["path"])
        for name in ("net", "classical"):
            d = det.detect(img, thresh=thresh) if name == "net" else classical_detect(img)
            if name == "classical" and d.score < 0.3:
                d.xy = None
            hit = d.xy is not None and m["vis"] and np.hypot(d.xy[0] - m["x"], d.xy[1] - m["y"]) <= tol
            res[name].append((m["vis"], d.xy is not None, hit))
    out = {}
    for name, r in res.items():
        r = np.array(r, dtype=bool)
        vis, pred, hit = r[:, 0], r[:, 1], r[:, 2]
        tp = hit.sum()
        out[name] = {
            "frames": int(len(r)),
            "visible_frames": int(vis.sum()),
            "recall_within_10px": float(tp / max(vis.sum(), 1)),
            "precision": float(tp / max(pred.sum(), 1)),
            "false_positive_rate_no_shuttle": float((pred & ~vis).sum() / max((~vis).sum(), 1)),
        }
    out["seconds_per_frame_net"] = (time.time() - t0) / len(idx) / 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    fetch()
    train_meta = extract("train", step=2)
    test_meta = extract("test", step=3)
    print(f"train frames {len(train_meta)} (visible {sum(m['vis'] for m in train_meta)}), test frames {len(test_meta)}")
    torch.manual_seed(0)
    net = ShuttleNet()
    if a.eval_only:
        net.load_state_dict(torch.load(WEIGHTS))
    else:
        sampler = Sampler(train_meta, np.random.default_rng(0))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.iters, pct_start=0.1)
        t0 = time.time()
        for it in range(a.iters):
            batch = [sampler.sample() for _ in range(a.batch)]
            x = torch.stack([to_tensor(c) for c, _ in batch])
            y = torch.from_numpy(np.stack([t for _, t in batch]))[:, None]
            net.train()
            loss = focal_loss(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if it % 100 == 0:
                print(f"it {it} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
            if it % 250 == 249:
                MODELS_DIR.mkdir(exist_ok=True)
                torch.save(net.state_dict(), WEIGHTS)
        torch.save(net.state_dict(), WEIGHTS)
    metrics = evaluate(net, test_meta)
    print(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "shuttle_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
