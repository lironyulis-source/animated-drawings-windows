"""Unit tests for the pure parts of the tools. No AnimatedDrawings install, no ffmpeg, no PyYAML needed.
Run from the repository folder:  python -m unittest discover -s tests -v"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ad_compose  # noqa: E402
import ad_render  # noqa: E402
import make_annotation as ma  # noqa: E402


def good_joints():
    pts = {n: [10 + 7 * i, 20 + 11 * i] for i, n in enumerate(ma.JOINT_PARENTS)}
    return pts


def parse_cfg(text):
    """Tiny parser for exactly the char_cfg.yaml layout we write."""
    lines = text.strip().split("\n")
    cfg = {"skeleton": []}
    cur = None
    for ln in lines:
        if ln.startswith("height:"):
            cfg["height"] = int(ln.split(":")[1])
        elif ln.startswith("width:"):
            cfg["width"] = int(ln.split(":")[1])
        elif ln.startswith("- loc:"):
            cur = {"loc": []}
            cfg["skeleton"].append(cur)
        elif ln.startswith("  - "):
            cur["loc"].append(int(ln[4:]))
        elif ln.startswith("  name:"):
            cur["name"] = ln.split(":")[1].strip()
        elif ln.startswith("  parent:"):
            v = ln.split(":")[1].strip()
            cur["parent"] = None if v == "null" else v
    return cfg


class HeartSprite(unittest.TestCase):
    def test_fits_box_no_clipped_lobes(self):
        for n in (64, 128, 256):
            a = np.asarray(ad_compose.make_heart(n))[..., 3]
            self.assertEqual(a.shape, (n, n))
            self.assertEqual(a[0].max(), 0, "top border")
            self.assertEqual(a[-1].max(), 0, "bottom border")
            self.assertEqual(a[:, 0].max(), 0, "left border")
            self.assertEqual(a[:, -1].max(), 0, "right border")
            self.assertGreater((a > 128).mean(), 0.3, "heart should fill a good part of the box")

    def test_both_lobes_present_and_symmetric(self):
        a = np.asarray(ad_compose.make_heart(200))[..., 3].astype(float)
        self.assertLess(abs(a[:, :100].sum() - a[:, 100:].sum()) / a.sum(), 0.02)
        top = a[: 200 // 3]
        self.assertGreater(top[:, :100].sum(), 0)
        self.assertGreater(top[:, 100:].sum(), 0)


class Grounding(unittest.TestCase):
    def test_percentile(self):
        bottoms = list(range(100, 200))  # 100 values
        self.assertEqual(ad_compose.ground_bottom(bottoms, 0.85), 185)

    def test_single_and_small(self):
        self.assertEqual(ad_compose.ground_bottom([500]), 500)
        self.assertEqual(ad_compose.ground_bottom([10, 30, 20]), 30)


class PropFrom(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(ad_compose.parse_prop_from("auto"), "auto")
        self.assertEqual(ad_compose.parse_prop_from("0.5,0.3"), (0.5, 0.3))
        with self.assertRaises(Exception):
            ad_compose.parse_prop_from("banana")
        with self.assertRaises(Exception):
            ad_compose.parse_prop_from("2,0.5")

    def test_red_patch_and_fallback(self):
        im = np.zeros((100, 60, 4), np.float32)
        im[..., 3] = 1
        self.assertIsNone(ad_compose.find_red_patch(im))
        (x, y), marker = ad_compose.launch_point(im, "auto")
        self.assertFalse(marker)
        self.assertAlmostEqual(x, 30)
        self.assertAlmostEqual(y, 35)
        im[40:50, 20:30, :3] = (0.9, 0.1, 0.1)
        (x, y), marker = ad_compose.launch_point(im, "auto")
        self.assertTrue(marker)
        self.assertAlmostEqual(x, 24.5)
        self.assertAlmostEqual(y, 44.5)

    def test_alias_heart(self):
        a = ad_compose.build_parser().parse_args(["f", "b", "o", "--heart", "x.png"])
        self.assertEqual(a.prop, "x.png")


class Joints(unittest.TestCase):
    def test_valid(self):
        j = ma.validate_joints(good_joints())
        self.assertEqual(len(j), 16)

    def test_missing_joint_clear_error(self):
        d = good_joints()
        del d["left_knee"]
        with self.assertRaises(ma.JointsError) as c:
            ma.validate_joints(d)
        self.assertIn("left_knee", str(c.exception))
        self.assertIn("missing", str(c.exception))

    def test_unknown_and_bad_value(self):
        d = good_joints()
        d["tail"] = [1, 2]
        with self.assertRaises(ma.JointsError):
            ma.validate_joints(d)
        d = good_joints()
        d["neck"] = [1]
        with self.assertRaises(ma.JointsError) as c:
            ma.validate_joints(d)
        self.assertIn("neck", str(c.exception))

    def test_template_is_rejected_until_filled(self):
        with open(os.path.join(ROOT, "examples", "joints-template.json"), encoding="utf-8") as fh:
            d = json.load(fh)
        with self.assertRaises(ma.JointsError) as c:
            ma.validate_joints(d)
        self.assertIn("[0, 0]", str(c.exception))

    def test_outside_image(self):
        with self.assertRaises(ma.JointsError):
            ma.validate_joints(good_joints(), (50, 50))

    def test_underscore_keys_ignored(self):
        d = good_joints()
        d["_comment"] = "hello"
        self.assertEqual(len(ma.validate_joints(d)), 16)


class CharCfg(unittest.TestCase):
    def test_structure(self):
        joints = ma.validate_joints(good_joints())
        cfg = parse_cfg(ma.build_cfg_yaml(joints, 5, 7, 200, 300))
        self.assertEqual((cfg["height"], cfg["width"]), (300, 200))
        sk = cfg["skeleton"]
        self.assertEqual(len(sk), 16)
        by = {s["name"]: s for s in sk}
        self.assertEqual({n: s["parent"] for n, s in by.items()}, ma.JOINT_PARENTS)
        self.assertEqual(sk[0]["name"], "root")
        self.assertIsNone(sk[0]["parent"])
        g = good_joints()
        self.assertEqual(by["neck"]["loc"], [g["neck"][0] - 5, g["neck"][1] - 7])

    def test_expected_parents(self):
        p = ma.JOINT_PARENTS
        self.assertEqual(p["hip"], "root")
        self.assertEqual(p["torso"], "hip")
        self.assertEqual(p["neck"], "torso")
        self.assertEqual(p["left_hand"], "left_elbow")
        self.assertEqual(p["right_foot"], "right_knee")
        self.assertEqual(p["left_hip"], "root")

    def test_end_to_end_alpha_image(self):
        with tempfile.TemporaryDirectory() as d:
            im = np.zeros((200, 100, 4), np.uint8)
            im[50:150, 30:70] = (200, 50, 50, 255)
            src = os.path.join(d, "c.png")
            Image.fromarray(im, "RGBA").save(src)
            jp = os.path.join(d, "j.json")
            with open(jp, "w", encoding="utf-8") as fh:
                json.dump({n: [50, 60 + i] for i, n in enumerate(ma.JOINT_PARENTS)}, fh)
            out = os.path.join(d, "out")
            ma.main([src, jp, out, "--overlay", os.path.join(d, "ov.png")])
            for f in ("texture.png", "mask.png", "char_cfg.yaml"):
                self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
            self.assertTrue(os.path.isfile(os.path.join(d, "ov.png")))
            with open(os.path.join(out, "char_cfg.yaml"), encoding="utf-8") as fh:
                cfg = parse_cfg(fh.read())
            self.assertEqual(len(cfg["skeleton"]), 16)


class ComposeSafety(unittest.TestCase):
    def test_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "o.mp4")
            with open(out, "w", encoding="utf-8") as fh:
                fh.write("keep")
            r = subprocess.run([sys.executable, os.path.join(ROOT, "ad_compose.py"), d, os.path.join(d, "bg.png"), out],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not overwriting", r.stderr)
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "keep")


class RenderHelpers(unittest.TestCase):
    def test_retarget(self):
        self.assertEqual(ad_render.retarget_for("jesse_dance"), "mixamo_fff")
        self.assertEqual(ad_render.retarget_for("dab"), "fair1_ppf")

    def test_parse_args(self):
        c, m, o, w, h, opts = ad_render.parse_args(["ch", "dab", "out", "800", "900", "--from", "1", "--to", "2.5"])
        self.assertEqual((c, m, o, w, h), ("ch", "dab", "out", 800, 900))
        self.assertEqual((opts["from"], opts["to"]), (1.0, 2.5))

    def test_parse_args_bvh(self):
        c, m, o, w, h, opts = ad_render.parse_args(["ch", "out", "--bvh", "a.bvh", "--start-frame", "2", "--end-frame", "9",
                                                    "--up", "+z", "--frame-time", "0.02", "--retarget", "mixamo_fff"])
        self.assertEqual((c, m, o, w, h), ("ch", None, "out", 600, 600))
        self.assertEqual((opts["bvh"], opts["start-frame"], opts["end-frame"], opts["up"], opts["frame-time"], opts["retarget"]),
                         ("a.bvh", 2, 9, "+z", 0.02, "mixamo_fff"))
        self.assertEqual(opts["groundplane-joint"], "LeftFoot")


TINY_BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 1 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftFoot
    {
      OFFSET 0 -1 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 -1 0
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -1 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -1 0
    }
  }
  JOINT LeftShoulder
  {
    OFFSET 1 2 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 1 0
    }
  }
  JOINT RightShoulder
  {
    OFFSET -1 2 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 1 0
    }
  }
}
MOTION
Frames: 10
Frame Time:\t0.0333333
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
"""


class BvhHelpers(unittest.TestCase):
    def test_header(self):
        h = ad_render.parse_bvh_header(TINY_BVH)
        self.assertEqual(h["frames"], 10)
        self.assertAlmostEqual(h["frame_time"], 0.0333333)
        self.assertEqual(h["joints"], ["Hips", "LeftUpLeg", "LeftFoot", "RightUpLeg", "LeftShoulder", "RightShoulder"])

    def test_not_a_bvh(self):
        with self.assertRaises(ValueError):
            ad_render.parse_bvh_header("hello world")
        with self.assertRaises(ValueError):
            ad_render.parse_bvh_header("HIERARCHY\nROOT A\n{\n}\nMOTION\n")

    def test_frame_range(self):
        self.assertEqual(ad_render.validate_frame_range(0, None, 10), (0, None))
        self.assertEqual(ad_render.validate_frame_range(2, 9, 10), (2, 9))
        for bad in ((-1, None), (10, None), (3, 3), (5, 2), (0, 10)):
            with self.assertRaises(ValueError, msg=str(bad)):
                ad_render.validate_frame_range(bad[0], bad[1], 10)

    def test_motion_cfg(self):
        h = ad_render.parse_bvh_header(TINY_BVH)
        c = ad_render.build_motion_cfg("x.bvh", h, 1, 8, None, "LeftFoot", "+z", 0.025)
        self.assertEqual(c["start_frame_idx"], 1)
        self.assertEqual(c["end_frame_idx"], 8)
        self.assertAlmostEqual(c["frame_time"], 0.0333333)
        self.assertEqual(c["groundplane_joint"], "LeftFoot")
        self.assertEqual(c["up"], "+z")
        self.assertEqual(c["forward_perp_joint_vectors"], [["LeftShoulder", "RightShoulder"], ["LeftUpLeg", "RightUpLeg"]])
        self.assertTrue(os.path.isabs(c["filepath"]))
        self.assertEqual(ad_render.build_motion_cfg("x.bvh", h, frame_time=0.01)["frame_time"], 0.01)

    def test_motion_cfg_errors(self):
        h = ad_render.parse_bvh_header(TINY_BVH)
        with self.assertRaises(ValueError) as c:
            ad_render.build_motion_cfg("x.bvh", h, groundplane_joint="Nope")
        self.assertIn("Nope", str(c.exception))
        with self.assertRaises(ValueError):
            ad_render.build_motion_cfg("x.bvh", h, up="+x")
        with self.assertRaises(ValueError):
            ad_render.build_motion_cfg("x.bvh", h, start_frame=4, end_frame=3)

    def test_read_header_from_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.bvh")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(TINY_BVH)
            self.assertEqual(ad_render.read_bvh_header(p)["frames"], 10)

    def test_resolve_retarget(self):
        self.assertTrue(ad_render.resolve_retarget("/r", "mixamo_fff").endswith("mixamo_fff.yaml"))
        self.assertTrue(os.path.isabs(ad_render.resolve_retarget("/r", "my/own.yaml")))


if __name__ == "__main__":
    unittest.main()
