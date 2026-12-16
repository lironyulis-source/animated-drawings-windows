"""Build an Animated Drawings character folder (texture.png, mask.png, char_cfg.yaml) from an image
plus a hand-made joints file.

usage: python make_annotation.py IMAGE JOINTS.json OUT_DIR [--key auto|alpha|green] [--overlay check.png]

IMAGE   an RGBA image with a transparent background (--key alpha), or a green-screen image (--key green).
        --key auto (default) uses the alpha channel if the image has real transparency, else keys green.
JOINTS  JSON with the 16 joints AD expects, each [x, y] in SOURCE image pixels (see examples/joints-template.json).
        'left'/'right' are the CHARACTER's own sides: its right is on the viewer's left when it faces you.
OUT_DIR gets texture.png (cropped to the character + margin), mask.png and char_cfg.yaml.
--overlay writes the cropped texture with bones and joints drawn on it, to check your coordinates.

Only needs numpy and Pillow (no PyYAML).
"""
import argparse
import json
import os
import sys

# name -> parent; order matters (AD reads the skeleton list in this order)
JOINT_PARENTS = {
    "root": None,
    "hip": "root",
    "torso": "hip",
    "neck": "torso",
    "right_shoulder": "torso",
    "right_elbow": "right_shoulder",
    "right_hand": "right_elbow",
    "left_shoulder": "torso",
    "left_elbow": "left_shoulder",
    "left_hand": "left_elbow",
    "right_hip": "root",
    "right_knee": "right_hip",
    "right_foot": "right_knee",
    "left_hip": "root",
    "left_knee": "left_hip",
    "left_foot": "left_knee",
}
MARGIN = 30


class JointsError(ValueError):
    pass


def validate_joints(data, image_size=None):
    """Return [(name, x, y, parent), ...] in AD order, or raise JointsError with a clear message."""
    if not isinstance(data, dict):
        raise JointsError("joints file must be a JSON object {name: [x, y], ...}")
    names = {k for k in data if not str(k).startswith("_")}
    missing = [n for n in JOINT_PARENTS if n not in names]
    if missing:
        raise JointsError("missing joint(s): " + ", ".join(missing))
    extra = sorted(names - set(JOINT_PARENTS))
    if extra:
        raise JointsError("unknown joint(s): " + ", ".join(extra))
    out = []
    for n, parent in JOINT_PARENTS.items():
        v = data[n]
        if (not isinstance(v, (list, tuple)) or len(v) != 2
                or not all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)):
            raise JointsError(f"joint '{n}' must be [x, y] numbers, got {v!r}")
        out.append((n, int(round(v[0])), int(round(v[1])), parent))
    if all(x == 0 and y == 0 for _, x, y, _ in out):
        raise JointsError("all joints are [0, 0]: fill in the template with real coordinates first")
    if image_size is not None:
        w, h = image_size
        for n, x, y, _ in out:
            if not (0 <= x < w and 0 <= y < h):
                raise JointsError(f"joint '{n}' at [{x}, {y}] is outside the {w}x{h} image")
    return out


def build_cfg_yaml(joints, x0, y0, width, height):
    """char_cfg.yaml text; joints are shifted into the cropped texture's coordinates. Hand-formatted (no PyYAML)."""
    lines = [f"height: {height}", f"width: {width}", "skeleton:"]
    for n, x, y, p in joints:
        lines += ["- loc:", f"  - {x - x0}", f"  - {y - y0}", f"  name: {n}", f"  parent: {p if p else 'null'}"]
    return "\n".join(lines) + "\n"


def crop_box(alpha, margin=MARGIN):
    """(x0, y0, x1, y1) of alpha > 0.5 plus margin, clamped to the image."""
    import numpy as np
    ys, xs = np.where(alpha > 0.5)
    if len(xs) == 0:
        raise JointsError("the image has no opaque pixels after keying")
    h, w = alpha.shape
    return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
            min(w, int(xs.max()) + margin), min(h, int(ys.max()) + margin))


def green_key(rgb):
    """rgb float array in 0..1 -> (despilled rgb, alpha). Keys a green-screen background."""
    import numpy as np
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    alpha = np.clip(1.0 - ((g - np.maximum(r, b)) - 0.12) / 0.25, 0, 1)
    out = rgb.copy()
    out[..., 1] = np.minimum(g, np.maximum(r, b) + 0.04)
    return out, alpha


def load_rgba(path, key="auto"):
    """-> (rgb float 0..1, alpha float 0..1)"""
    import numpy as np
    from PIL import Image
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
    if key == "auto":
        if has_alpha:
            a = np.asarray(im.convert("RGBA"))[..., 3]
            key = "alpha" if a.min() < 250 else "green"
        else:
            key = "green"
    if key == "alpha":
        if not has_alpha:
            raise JointsError("--key alpha needs an image with an alpha channel")
        arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        return arr[..., :3], arr[..., 3]
    return green_key(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)


def draw_overlay(tex_rgba_uint8, joints, x0, y0):
    from PIL import Image, ImageDraw
    im = Image.fromarray(tex_rgba_uint8, "RGBA").convert("RGB")
    d = ImageDraw.Draw(im)
    pos = {n: (x - x0, y - y0) for n, x, y, _ in joints}
    for n, _, _, p in joints:
        if p:
            d.line((*pos[p], *pos[n]), fill=(255, 0, 255), width=5)
    for n, (x, y) in pos.items():
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=(255, 255, 0), outline=(0, 0, 0))
    return im


def main(argv=None):
    import numpy as np
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("joints")
    ap.add_argument("out_dir")
    ap.add_argument("--key", choices=["auto", "alpha", "green"], default="auto")
    ap.add_argument("--overlay", help="write a skeleton check image here")
    a = ap.parse_args(argv)
    try:
        with open(a.joints, encoding="utf-8") as fh:
            data = json.load(fh)
        rgb, alpha = load_rgba(a.image, a.key)
        joints = validate_joints(data, (rgb.shape[1], rgb.shape[0]))
        x0, y0, x1, y1 = crop_box(alpha)
    except (JointsError, OSError, json.JSONDecodeError) as e:
        sys.exit(f"error: {e}")
    os.makedirs(a.out_dir, exist_ok=True)
    tex = (np.dstack([rgb, alpha])[y0:y1, x0:x1] * 255).astype(np.uint8)
    Image.fromarray(tex, "RGBA").save(os.path.join(a.out_dir, "texture.png"))
    Image.fromarray(((alpha[y0:y1, x0:x1] > 0.5) * 255).astype(np.uint8), "L").save(os.path.join(a.out_dir, "mask.png"))
    h, w = y1 - y0, x1 - x0
    with open(os.path.join(a.out_dir, "char_cfg.yaml"), "w", encoding="utf-8") as fh:
        fh.write(build_cfg_yaml(joints, x0, y0, w, h))
    if a.overlay:
        draw_overlay(tex, joints, x0, y0).save(a.overlay)
    print("crop", (x0, y0, x1, y1), "size", (w, h))


if __name__ == "__main__":
    main()
