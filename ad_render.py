"""Render one Animated Drawings motion for a hand-annotated character, with a hidden window.

Run with the Python from the AnimatedDrawings venv (see setup.ps1); the working directory must be the
AnimatedDrawings repo folder (or pass --repo):

  python ad_render.py CHAR_DIR MOTION_NAME OUT [W H] [--from S --to S] [--repo DIR]
  python ad_render.py CHAR_DIR OUT [W H] --bvh PATH.bvh [bvh options] [--from S --to S] [--repo DIR]

OUT ending in .gif  -> AD's own GIF writer (256 colours; 100 fps BVHs play at half speed).
Any other OUT       -> a NEW folder of RGBA PNG frames, cropped to the character, with offsets and the true
                       fps in frames.json (input for ad_compose.py).
MOTION_NAME: dab | jesse_dance | jumping | jumping_jacks | wave_hello | zombie
CHAR_DIR: a folder with texture.png, mask.png, char_cfg.yaml (AD's examples/characters/char1, or make_annotation.py output).

Your own motion (--bvh PATH.bvh), options:
  --frame-time S         seconds per BVH frame (default: the "Frame Time:" line of the file)
  --start-frame N        first BVH frame used (default 0)
  --end-frame N          last BVH frame used, inclusive (default: the last frame)
  --groundplane-joint J  BVH joint that touches the ground (default LeftFoot; it must exist in your file)
  --up +y|+z             which BVH axis points up (default +y; AD's CMU/FAIR files use +z, Mixamo/Rokoko exports +y)
  --scale F              BVH units -> scene units (default 0.005 for +y files / mixamo_fff, else 0.025)
  --retarget NAME|PATH   retarget preset or yaml file (default fair1_ppf; use mixamo_fff for Mixamo/Rokoko skeletons)
A motion yaml (<OUT>.motion.yaml) is written next to the output and used for the render.
"""
import json, os, sys
from pathlib import Path

RETARGET = {"jesse_dance": "mixamo_fff"}  # BVH skeletons differ per motion; everything else uses fair1_ppf
DEFAULT_RETARGET = "fair1_ppf"
# Both bundled presets (fair1_ppf, mixamo_fff) drive the feet from LeftFoot/RightFoot, so LeftFoot is the default ground joint.
DEFAULT_GROUNDPLANE = "LeftFoot"
FORWARD_PERP_JOINTS = [["LeftShoulder", "RightShoulder"], ["LeftUpLeg", "RightUpLeg"]]


def retarget_for(motion):
    return RETARGET.get(motion, DEFAULT_RETARGET)


def parse_bvh_header(text):
    """-> {"joints": [names in file order], "frames": int, "frame_time": float} from the BVH text.
    Raises ValueError with a clear message if the file does not look like a BVH."""
    joints, frames, frame_time = [], None, None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("ROOT ", "JOINT ")):
            parts = line.split()
            if len(parts) >= 2:
                joints.append(parts[1])
        elif line.lower().startswith("frames:"):
            frames = int(line.split(":", 1)[1])
        elif line.lower().startswith("frame time:"):
            frame_time = float(line.split(":", 1)[1])
            break
    if not joints or not text.lstrip().startswith("HIERARCHY"):
        raise ValueError("not a BVH file: no HIERARCHY / ROOT / JOINT found")
    if frames is None or frame_time is None:
        raise ValueError("BVH has no 'Frames:' / 'Frame Time:' lines")
    if frames <= 0 or frame_time <= 0:
        raise ValueError(f"BVH header has Frames={frames}, Frame Time={frame_time}")
    return {"joints": joints, "frames": frames, "frame_time": frame_time}


def read_bvh_header(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = []
        for ln in fh:
            lines.append(ln)
            if ln.strip().lower().startswith("frame time:"):
                break
    return parse_bvh_header("".join(lines))


def validate_frame_range(start, end, frames):
    """start/end are inclusive 0-based frame indices; end None = last frame. Returns (start, end_or_None)."""
    if start < 0:
        raise ValueError(f"--start-frame must be >= 0, got {start}")
    if start >= frames:
        raise ValueError(f"--start-frame {start} is beyond the file ({frames} frames)")
    if end is not None:
        if end >= frames:
            raise ValueError(f"--end-frame {end} must be below the frame count ({frames})")
        if end <= start:
            raise ValueError(f"--end-frame {end} must be greater than --start-frame {start}")
    return start, end


def build_motion_cfg(bvh_path, header, start_frame=0, end_frame=None, frame_time=None,
                     groundplane_joint=DEFAULT_GROUNDPLANE, up="+y", scale=0.025):
    """The AD motion-config dict for a user BVH (validated against the parsed header)."""
    if up not in ("+y", "+z"):
        raise ValueError(f"--up must be +y or +z, got {up!r}")
    if groundplane_joint not in header["joints"]:
        raise ValueError(f"groundplane joint {groundplane_joint!r} is not in the BVH; joints: " + ", ".join(header["joints"]))
    for pair in FORWARD_PERP_JOINTS:
        for j in pair:
            if j not in header["joints"]:
                raise ValueError(f"BVH has no joint {j!r} (needed to find which way the body faces); joints: " + ", ".join(header["joints"]))
    start, end = validate_frame_range(start_frame, end_frame, header["frames"])
    ft = header["frame_time"] if frame_time is None else float(frame_time)
    if ft <= 0:
        raise ValueError("--frame-time must be > 0")
    return {
        "filepath": str(Path(bvh_path).resolve()),
        "start_frame_idx": start,
        "end_frame_idx": end,
        "frame_time": float(ft),
        "groundplane_joint": groundplane_joint,
        "forward_perp_joint_vectors": [list(p) for p in FORWARD_PERP_JOINTS],
        "scale": float(scale),
        "up": up,
    }


def resolve_retarget(repo, value):
    """A preset name (examples/config/retarget/NAME.yaml in the repo) or a path to a yaml file -> absolute path string."""
    if value.lower().endswith((".yaml", ".yml")) or os.sep in value or "/" in value:
        return str(Path(value).resolve())
    return str(Path(repo) / "examples" / "config" / "retarget" / (value + ".yaml"))


def parse_args(argv):
    args = list(argv)
    opts = {"from": None, "to": None, "repo": None, "bvh": None, "frame-time": None, "start-frame": 0,
            "end-frame": None, "groundplane-joint": DEFAULT_GROUNDPLANE, "up": "+y", "scale": None, "retarget": None}
    casts = {"from": float, "to": float, "repo": str, "bvh": str, "frame-time": float, "start-frame": int,
             "end-frame": int, "groundplane-joint": str, "up": str, "scale": float, "retarget": str}
    for name, cast in casts.items():
        key = "--" + name
        if key in args:
            i = args.index(key)
            if i + 1 >= len(args):
                sys.exit(f"{key} needs a value")
            opts[name] = cast(args[i + 1])
            del args[i:i + 2]
    need = 2 if opts["bvh"] else 3
    if len(args) < need:
        sys.exit(__doc__)
    if opts["bvh"]:
        char_dir, motion, out, rest = args[0], None, args[1], args[2:]
    else:
        char_dir, motion, out, rest = args[0], args[1], args[2], args[3:]
    w, h = (int(rest[0]), int(rest[1])) if len(rest) > 1 else (600, 600)
    return char_dir, motion, out, w, h, opts


def main():
    import glfw
    import numpy as np
    import yaml
    from PIL import Image

    char_dir, motion, out, w, h, opts = parse_args(sys.argv[1:])
    if os.path.exists(out):
        sys.exit(f"{out} exists: not overwriting")
    png_mode = not out.lower().endswith(".gif")
    t_from, t_to = opts["from"], opts["to"]

    _orig = glfw.create_window

    def _hidden(*a, **k):  # never show a window on the screen
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        return _orig(*a, **k)

    glfw.create_window = _hidden
    import animated_drawings.render  # noqa: E402
    from animated_drawings.controller import video_render_controller as vrc  # noqa: E402

    class PNGSeqWriter(vrc.VideoWriter):
        """RGBA frames cropped to the character's bounding box; frames.json keeps the offsets."""

        def __init__(self, controller):
            self.c = controller
            self.n = 0
            self.meta = {"fps": round(1 / controller.delta_t, 3),
                         "size": [controller.video_width, controller.video_height], "frames": []}
            os.makedirs(out)

        def process_frame(self, frame):
            t = self.n * self.c.delta_t
            self.n += 1
            if (t_from is not None and t < t_from) or (t_to is not None and t > t_to):
                return
            rgba = frame[:, :, [2, 1, 0, 3]]
            ys, xs = np.nonzero(rgba[:, :, 3] > 0)
            if len(xs) == 0:
                box = [0, 0, 1, 1]
            else:
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            name = f"f{self.n - 1:05d}.png"
            Image.fromarray(np.ascontiguousarray(rgba[box[1]:box[3], box[0]:box[2]])).save(
                os.path.join(out, name), compress_level=3)
            self.meta["frames"].append({"t": round(t, 4), "file": name, "box": box})

        def cleanup(self):
            with open(os.path.join(out, "frames.json"), "w", encoding="utf-8") as fh:
                json.dump(self.meta, fh)

    if png_mode:
        vrc.VideoWriter.create_video_writer = staticmethod(lambda controller: PNGSeqWriter(controller))

    repo = Path(opts["repo"]).resolve() if opts["repo"] else Path.cwd()
    if opts["bvh"]:
        retarget = resolve_retarget(repo, opts["retarget"] or DEFAULT_RETARGET)
        scale = opts["scale"]
        if scale is None:
            scale = 0.005 if (opts["up"] == "+y" or "mixamo" in os.path.basename(retarget)) else 0.025
        try:
            mcfg = build_motion_cfg(opts["bvh"], read_bvh_header(opts["bvh"]), opts["start-frame"], opts["end-frame"],
                                    opts["frame-time"], opts["groundplane-joint"], opts["up"], scale)
        except (ValueError, OSError) as e:
            sys.exit(f"error: {e}")
        motion_cfg = Path(str(Path(out).resolve()) + ".motion.yaml")
        motion_cfg.write_text(yaml.dump(mcfg, sort_keys=False), encoding="utf-8")
    else:
        motion_cfg = repo / "examples" / "config" / "motion" / f"{motion}.yaml"
        retarget = resolve_retarget(repo, opts["retarget"] or retarget_for(motion))
    target = Path(out).resolve() if not png_mode else Path(out).resolve().with_suffix(".gif")
    cfg = {
        "scene": {"ANIMATED_CHARACTERS": [{
            "character_cfg": str(Path(char_dir, "char_cfg.yaml").resolve()),
            "motion_cfg": str(motion_cfg),
            "retarget_cfg": retarget}]},
        "view": {"WINDOW_DIMENSIONS": [w, h]},
        "controller": {"MODE": "video_render", "OUTPUT_VIDEO_PATH": str(target)},
    }
    mvc = Path(str(Path(out).resolve()) + ".mvc.yaml")
    mvc.write_text(yaml.dump(cfg), encoding="utf-8")
    animated_drawings.render.start(str(mvc))
    print("done", out)


if __name__ == "__main__":
    main()
