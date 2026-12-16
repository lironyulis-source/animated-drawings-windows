"""Polished composite of an Animated Drawings frame folder (from ad_render.py) onto a background image.

Grounded feet + contact shadow, depth blur, slow push-in, motion blur, warm grade + rim light, floating motes,
and at the end a prop (a code-drawn heart by default) glows, leaves the character, flies to the sky and bursts.
Video only (no audio). Never overwrites. Needs numpy, Pillow and ffmpeg on PATH.

usage: python ad_compose.py FRAMES_DIR BG_IMAGE OUT.mp4 [--start S] [--dur S] [--throw S] [--height F]
                            [--prop PATH.png] [--prop-from auto|chest-red|X,Y]

BG_IMAGE   any image you supply (cover-cropped to 1080x1920, vertical).
--prop     any RGBA image to use instead of the built-in heart (--heart is an alias).
--prop-from  where the prop leaves the character:
             auto      (default) a red patch on the chest if one is found, else the upper-middle of the character
             chest-red red patch only (falls back to the upper-middle when none is found)
             X,Y       fractions of the character's bounding box, e.g. 0.5,0.35 (0,0 = top-left, 1,1 = bottom-right)
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_LAUNCH_FRACTION = (0.5, 0.35)


# ---------------------------------------------------------------- pure helpers (unit-tested)
def make_heart(n=256):
    """Code-drawn glossy heart as an n x n RGBA image: red body, gold rim, soft highlight.
    The shape is centred so that it fits the box with a margin: alpha is 0 on all four borders."""
    ss = 3
    m = n * ss
    yy, xx = np.mgrid[0:m, 0:m].astype(np.float64)
    x = (xx - m / 2) / (m * 0.40)
    y = -(yy - m * 0.55) / (m * 0.40)

    def inside(px, py):
        return (px * px + py * py - 1) ** 3 - px * px * py ** 3 <= 0

    body = inside(x, y)
    core = inside(x / 0.84, (y - 0.08) / 0.84)          # slightly shrunk copy: everything outside it is rim
    t = np.clip((y + 1.0) / 2.3, 0, 1)                   # 0 at the tip, 1 at the lobes
    red = np.stack([0.72 + 0.26 * t, 0.05 + 0.10 * t, 0.10 + 0.08 * t], -1)
    gold = np.array([0.98, 0.78, 0.30])
    rgb = np.where(core[..., None], red, gold)
    hl = np.exp(-(((x + 0.42) / 0.30) ** 2 + ((y - 0.62) / 0.17) ** 2))   # upper-left gloss
    rgb = np.clip(rgb + (hl * 0.55 * core)[..., None], 0, 1)
    rgba = np.dstack([rgb * body[..., None], body.astype(np.float64)])
    # premultiplied downsample, then un-premultiply
    img = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")
    small = np.asarray(img.resize((n, n), Image.BOX), np.float64) / 255.0
    a = small[..., 3:4]
    col = np.where(a > 0, small[..., :3] / np.maximum(a, 1e-6), 0)
    out = np.dstack([np.clip(col, 0, 1), a[..., 0]])
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def ground_bottom(bottoms, pct=0.85):
    """The y that counts as 'the ground' for the feet: the pct-percentile of the per-frame lowest pixel,
    so the feet touch the ground most of the time (the very lowest frames sink a little)."""
    b = sorted(bottoms)
    return b[min(len(b) - 1, int(len(b) * pct))]


def parse_prop_from(text):
    """'auto' | 'chest-red' | (fx, fy) fractions."""
    t = str(text).strip().lower()
    if t in ("auto", "chest-red"):
        return t
    try:
        fx, fy = (float(p) for p in t.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("--prop-from must be auto, chest-red or X,Y (fractions of the character box)")
    if not (0 <= fx <= 1 and 0 <= fy <= 1):
        raise argparse.ArgumentTypeError("--prop-from X,Y must be between 0 and 1")
    return (fx, fy)


def find_red_patch(im):
    """Centre (x, y) in frame pixels of a saturated red patch in the chest band, or None. im = float RGBA 0..1."""
    h0 = im.shape[0]
    r, g, b, al = im[..., 0], im[..., 1], im[..., 2], im[..., 3]
    m = (r > 0.66) & (g < 0.28) & (b < 0.32) & (al > 0.8)
    m[: int(h0 * 0.18)] = False
    m[int(h0 * 0.65):] = False   # skip the head (top) and the legs
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    return float(xs.mean()), float(ys.mean())


def launch_point(im, mode):
    """Where the prop leaves the character, in frame pixels. Returns ((x, y), found_marker):
    found_marker is True when the point is a real marker (red patch / explicit X,Y) so a glow makes sense."""
    if isinstance(mode, tuple):
        return (mode[0] * im.shape[1], mode[1] * im.shape[0]), True
    p = find_red_patch(im)
    if p is not None:
        return p, True
    return (DEFAULT_LAUNCH_FRACTION[0] * im.shape[1], DEFAULT_LAUNCH_FRACTION[1] * im.shape[0]), False


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("bg")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.3, help="source second where the clip starts")
    ap.add_argument("--dur", type=float, default=8.0)
    ap.add_argument("--throw", type=float, default=5.6, help="output second when the prop leaves the character")
    ap.add_argument("--height", type=float, default=0.45, help="standing height as a share of the frame")
    ap.add_argument("--prop", "--heart", dest="prop", default=None, help="RGBA image to fly instead of the built-in heart")
    ap.add_argument("--prop-from", dest="prop_from", type=parse_prop_from, default="auto")
    return ap


# ---------------------------------------------------------------- the compositor
def main(argv=None):
    a = build_parser().parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: not overwriting")
    if not os.path.isfile(os.path.join(a.frames, "frames.json")):
        sys.exit(f"{a.frames}/frames.json not found: render with ad_render.py to a folder first")

    W, H, FPS = 1080, 1920, 30
    GROUND = int(H * 0.80)
    rng = np.random.default_rng(11)
    with open(os.path.join(a.frames, "frames.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    SFPS = meta["fps"]
    FR = meta["frames"]
    idx_of = lambda ts: max(0, min(len(FR) - 1, int(round(ts * SFPS))))

    # ---- scale and placement from the frames we use ----
    used = FR[idx_of(a.start): idx_of(a.start + a.dur) + 2]
    heights = sorted(f["box"][3] - f["box"][1] for f in used)
    S = a.height * H / heights[len(heights) // 2]
    BOTTOM = ground_bottom([f["box"][3] for f in used], 0.85)
    CX = sorted((f["box"][0] + f["box"][2]) / 2 for f in used)[len(used) // 2]
    to_screen = lambda xw, yw: (W / 2 + (xw - CX) * S, GROUND + (yw - BOTTOM) * S)

    # ---- background: cover-crop with margin for the push-in, light depth blur ----
    bg = Image.open(a.bg).convert("RGB")
    s0 = max(W / bg.width, H / bg.height)
    bg = bg.resize((round(bg.width * s0), round(bg.height * s0)), Image.LANCZOS)
    bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
    bg = bg.filter(ImageFilter.GaussianBlur(2.2))
    BG = np.asarray(bg, np.float32) / 255.0

    cache = {}

    def load(i):
        if i not in cache:
            f = FR[i]
            im = np.asarray(Image.open(os.path.join(a.frames, f["file"])).convert("RGBA"), np.float32) / 255.0
            cache[i] = (im, f["box"])
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
        return cache[i]

    def char_layer(ts):
        """Motion-blurred character (3 sub-frames over a 1/60 s shutter), scaled, premultiplied RGB + alpha in screen space."""
        acc_rgb = np.zeros((H, W, 3), np.float32)
        acc_a = np.zeros((H, W), np.float32)
        subs = [idx_of(ts - 0.008), idx_of(ts), idx_of(ts + 0.008)]
        info = None
        for k in subs:
            im, box = load(k)
            h0, w0 = im.shape[:2]
            sw, sh = max(1, round(w0 * S)), max(1, round(h0 * S))
            pil = Image.fromarray((im * 255).astype(np.uint8), "RGBA").resize((sw, sh), Image.LANCZOS)
            arr = np.asarray(pil, np.float32) / 255.0
            x0, y0 = to_screen(box[0], box[1])
            x0, y0 = int(round(x0)), int(round(y0))
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
            if xa < xb and ya < yb:
                p = arr[ya - y0:yb - y0, xa - x0:xb - x0]
                acc_rgb[ya:yb, xa:xb] += p[..., :3] * p[..., 3:4]
                acc_a[ya:yb, xa:xb] += p[..., 3]
            if k == subs[1]:
                info = (im, box)
        return acc_rgb / 3, acc_a / 3, info

    def prop_origin(info):
        """(screen point, has_marker) where the prop leaves the character."""
        im, box = info
        (px, py), marker = launch_point(im, a.prop_from)
        if a.prop_from == "chest-red":
            marker = marker and find_red_patch(im) is not None
        return to_screen(box[0] + px, box[1] + py), marker

    def feet_x(info):
        im, box = info
        al = im[..., 3]
        rows = np.nonzero(al.max(axis=1) > 0.5)[0]
        if len(rows) == 0:
            return W / 2, 0
        low = al[rows[-1] - min(12, rows[-1]):rows[-1] + 1]
        xs = np.nonzero(low.max(axis=0) > 0.5)[0]
        sx, _ = to_screen(box[0] + xs.mean(), 0)
        lift = (BOTTOM - (box[1] + rows[-1])) * S
        return sx, lift

    # ---- sprites ----
    PROP = Image.open(a.prop).convert("RGBA") if a.prop else make_heart(256)

    def heart_sprite(size, angle=0.0):
        """The prop scaled to `size` px wide and tilted by `angle` degrees."""
        w = max(8, int(size))
        h = max(8, round(w * PROP.height / PROP.width))
        im = PROP.resize((w, h), Image.LANCZOS)
        if angle:
            im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
        arr = np.asarray(im, np.float32) / 255.0
        return arr[..., :3], arr[..., 3]

    def sparkle(r):
        n = int(r * 6) | 1
        h = n // 2
        y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
        core = np.exp(-(x * x + y * y) / (2 * (r * 0.5) ** 2))
        rays = np.exp(-np.abs(y) / (r * .18)) * np.exp(-np.abs(x) / (r * 1.5)) + np.exp(-np.abs(x) / (r * .18)) * np.exp(-np.abs(y) / (r * 1.5))
        return np.clip(core + .8 * rays, 0, 1.5)

    def soft(r):
        n = int(r * 6) | 1
        h = n // 2
        y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
        return np.exp(-(x * x + y * y) / (2 * r * r))

    def add_glow(f, patch, cx, cy, col, k):
        h = patch.shape[0] // 2
        x0, y0 = int(cx) - h, int(cy) - h
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + patch.shape[1]), min(H, y0 + patch.shape[0])
        if xa >= xb or ya >= yb:
            return
        f[ya:yb, xa:xb] += (k * patch[ya - y0:yb - y0, xa - x0:xb - x0])[..., None] * np.array(col, np.float32)

    def over(f, rgb, al, cx, cy):
        hh, ww = al.shape
        x0, y0 = int(cx - ww / 2), int(cy - hh / 2)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
        if xa >= xb or ya >= yb:
            return
        A = al[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
        f[ya:yb, xa:xb] = f[ya:yb, xa:xb] * (1 - A) + rgb[ya - y0:yb - y0, xa - x0:xb - x0] * A

    ease = lambda u: 0.5 - 0.5 * math.cos(math.pi * min(1, max(0, u)))
    SP = {r_: sparkle(r_) for r_ in (2.5, 3.5, 5.0, 7.0)}
    MOTE = {r_: soft(r_) for r_ in (1.6, 2.4, 3.4)}
    motes = [(rng.uniform(0, W), rng.uniform(H * 0.25, H * 0.95), rng.uniform(8, 22), rng.uniform(0, 6.28),
              rng.choice([1.6, 2.4, 3.4])) for _ in range(46)]
    burst = [(rng.uniform(0, 6.283), rng.uniform(90, 230), rng.choice([2.5, 3.5, 5.0])) for _ in range(28)]
    mini = [(rng.uniform(-2.6, -0.5), rng.uniform(140, 260), rng.uniform(26, 44)) for _ in range(7)]

    yy_, xx_ = np.mgrid[0:H, 0:W].astype(np.float32)
    VIG = 1 - 0.28 * np.clip(((xx_ - W / 2) / (W * 0.75)) ** 2 + ((yy_ - H * 0.52) / (H * 0.7)) ** 2, 0, 1)
    WARM = np.array([1.04, 1.0, 0.93], np.float32)

    GLOW_START, LAUNCH = a.throw - 0.7, a.throw
    FLY = 1.3
    POP = LAUNCH + FLY
    TARGET = (W * 0.70, H * 0.17)
    trail, p0 = [], None

    part = a.out + ".part.mp4"
    enc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                            "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", part], stdin=subprocess.PIPE)
    N = int(a.dur * FPS)
    for i in range(N):
        t = i / FPS
        ts = a.start + t
        f = BG.copy()
        # drifting motes behind the character (warm pollen in the sunlight)
        for (mx, my, sp, ph, r) in motes[:30]:
            x = (mx + 18 * math.sin(t * 0.7 + ph)) % W
            y = (my - sp * t) % H
            add_glow(f, MOTE[r], x, y, (1.0, 0.95, 0.75), 0.35 + 0.25 * math.sin(t * 2.3 + ph))
        rgb, al, info = char_layer(ts)
        # contact shadow (smaller and lighter when the feet leave the ground)
        fx, lift = feet_x(info)
        k = max(0.25, 1 - lift / 260)
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).ellipse((fx - 190 * k, GROUND - 26, fx + 190 * k, GROUND + 22), fill=int(235 * k))
        ImageDraw.Draw(sh).ellipse((fx - 95 * k, GROUND - 12, fx + 95 * k, GROUND + 10), fill=int(255 * k))
        sha = np.asarray(sh.filter(ImageFilter.GaussianBlur(12)), np.float32)[..., None] / 255.0
        f = f * (1 - 0.62 * sha) + 0.62 * sha * np.array([0.06, 0.12, 0.05], np.float32)
        # warm grade + rim light from the upper left, then over the background
        edge = np.clip(al - np.roll(np.roll(al, 4, 0), 4, 1), 0, 1)[..., None]
        rgb = rgb * WARM + edge * al[..., None] * np.array([0.30, 0.26, 0.18], np.float32)
        f = f * (1 - al[..., None]) + rgb
        # glow at the launch point: soft pulse while dancing, a strong glow before the throw
        hp, marker = prop_origin(info)
        if marker and t < LAUNCH + 0.3:
            build = ease((t - GLOW_START) / (LAUNCH - GLOW_START)) if t >= GLOW_START else 0
            kk = 0.18 + 0.12 * math.sin(2 * math.pi * 2.0 * t) + 1.4 * build
            if t > LAUNCH:
                kk *= max(0, 1 - (t - LAUNCH) / 0.3)
            d2 = (xx_ - hp[0]) ** 2 + (yy_ - hp[1]) ** 2
            f += (kk * 0.45 * np.exp(-d2 / (2 * 26 ** 2)))[..., None] * np.array([1.0, .35, .3], np.float32)
            f += (kk * 0.18 * np.exp(-d2 / (2 * 80 ** 2)))[..., None] * np.array([1.0, .75, .4], np.float32)
        # the flying prop
        if t >= LAUNCH:
            if p0 is None:
                p0 = hp
            u = (t - LAUNCH) / FLY
            side = 1 if TARGET[0] >= p0[0] else -1
            p1 = (p0[0] + side * 430, p0[1] - 120)          # out to the side first, never across the face
            if u <= 1:
                e = ease(u) * 0.5 + u * 0.5
                px = (1 - e) ** 2 * p0[0] + 2 * (1 - e) * e * p1[0] + e * e * TARGET[0]
                py = (1 - e) ** 2 * p0[1] + 2 * (1 - e) * e * p1[1] + e * e * TARGET[1]
                trail.append((px, py, t))
                for (tx, ty, tt) in trail[-18:]:
                    age = t - tt
                    if age < 0.6:
                        add_glow(f, SP[3.5], tx + rng.normal(0, 7), ty + rng.normal(0, 7), (1, .85, .5), 0.9 * (1 - age / 0.6))
                size = 34 + 120 * ease(min(1, u * 1.6)) + 20 * u
                hr, ha = heart_sprite(size * (1 + 0.07 * math.sin(t * 14)), 9 * math.sin(t * 7))
                add_glow(f, SP[7.0], px, py, (1, .5, .45), 0.7)
                over(f, hr, ha, px, py)
            else:
                age = t - POP
                for (ang, dist, rr) in burst:
                    q = min(1, age / 0.9)
                    add_glow(f, SP[rr], TARGET[0] + math.cos(ang) * dist * ease(q), TARGET[1] + math.sin(ang) * dist * ease(q) + 60 * q * q,
                             (1, .8, .55) if rr < 4 else (1, .45, .5), max(0, 1 - age / 1.2))
                for (ang, dist, sz) in mini:   # little props drift down
                    q = min(1, age / 1.4)
                    hr, ha = heart_sprite(sz)
                    over(f, hr, ha * max(0, 1 - max(0, age - 0.9) / 0.6), TARGET[0] + math.cos(ang) * dist * ease(q),
                         TARGET[1] + math.sin(ang) * dist * ease(q) + 220 * q)
                if age < 0.35:
                    hr, ha = heart_sprite(160 * (1 + age * 2))
                    over(f, hr, ha * (1 - age / 0.35), TARGET[0], TARGET[1])
        # front motes, vignette, gentle contrast, light grain
        for (mx, my, sp, ph, r) in motes[30:]:
            x = (mx + 24 * math.sin(t * 0.5 + ph)) % W
            y = (my - sp * 1.6 * t) % H
            add_glow(f, MOTE[r], x, y, (1.0, 0.97, 0.85), 0.45 + 0.3 * math.sin(t * 1.7 + ph))
        f = np.clip(f, 0, 1.2) * VIG[..., None]
        f = 0.5 + (f - 0.5) * 1.05
        f += rng.normal(0, 0.008, (H, W, 1)).astype(np.float32)
        img = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8))
        # slow push-in towards the character (cinematic camera)
        z = 1 + 0.06 * ease(t / a.dur)
        cw, ch = W / z, H / z
        cx0 = W / 2 - cw / 2
        cy0 = min(max(GROUND - 0.6 * a.height * H - ch / 2, 0), H - ch)
        img = img.resize((W, H), Image.LANCZOS, box=(cx0, cy0, cx0 + cw, cy0 + ch))
        enc.stdin.write(img.tobytes())
        if i % 30 == 0:
            print(f"{i}/{N}", flush=True)
    enc.stdin.close()
    enc.wait()
    if enc.returncode == 0:
        os.replace(part, a.out)
        print("done", a.out)
    else:
        sys.exit("ffmpeg failed")


if __name__ == "__main__":
    main()
