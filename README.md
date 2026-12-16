# animated-drawings-windows

Make a hand-drawn (or generated) character dance on Windows with Meta's
[AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings), without TorchServe or Docker, and
compose the result onto your own background as a polished vertical video.

It is a small set of scripts around the upstream library:

| file | what it does |
|---|---|
| `setup.ps1` | installs AnimatedDrawings into a uv Python 3.10 venv with pinned dependencies (no TorchServe/Docker) |
| `make_annotation.py` | builds `texture.png`, `mask.png`, `char_cfg.yaml` from your image and a hand-made joints file |
| `ad_render.py` | renders a motion with a hidden window; writes cropped RGBA PNG frames plus `frames.json` with the true fps |
| `ad_compose.py` | composites the frames onto a background (grounding, shadow, depth blur, push-in, motion blur, rim light, motes, flying prop) |

## Why

- The official repository was archived in September 2025 and is Mac/Linux focused.
- Its automatic annotation needs TorchServe in Docker. Hand-made annotation is simple and often more accurate, so this skips the detector entirely.
- The built-in GIF output has 256 colours, and its writer clamps each frame to at least 20 ms, so 100 fps BVH motions play at half speed.
- The built-in MP4 output drops the alpha channel, so you cannot place the character on a background.

Here frames are written as RGBA PNGs with the true fps, and composited by `ad_compose.py`.

## Requirements

- Windows 10/11
- [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) on PATH
- [ffmpeg](https://ffmpeg.org/) on PATH (only for `ad_compose.py`)
- about 450 MB of disk space for the install
- a GPU/driver with OpenGL (rendering uses a hidden GLFW window)
- for `make_annotation.py` / `ad_compose.py` / the tests: Python with `numpy` and `Pillow`. The install from `setup.ps1` already has both.

## Quick start (with AnimatedDrawings' own example character)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1          # installs into .\animdraw (use -InstallDir to change)

cd animdraw\repo
..\venv\Scripts\python.exe ..\..\ad_render.py examples\characters\char1 jesse_dance ..\..\frames_dance 600 600
```

Pick any motion from the table below. `char1` is the example character that ships
with AnimatedDrawings (MIT licence, (c) Meta); no other sample images are included here.
The output folder must not exist (the script never overwrites). It will contain `f00000.png ...` and `frames.json`.

Compose onto any vertical-friendly background you provide (any image; it is cover-cropped to 1080x1920):

```powershell
cd ..\..
animdraw\venv\Scripts\python.exe ad_compose.py frames_dance my_background.jpg out.mp4 --start 0.3 --dur 8
```

Options: `--throw S` (second at which the prop leaves the character), `--height F` (share of the frame height),
`--prop PATH.png` (any RGBA image instead of the built-in heart; `--heart` is an alias),
`--prop-from auto|chest-red|X,Y` (where the prop starts; default `auto` = a red patch on the chest if there is one,
otherwise the upper-middle of the character; `X,Y` are fractions of the character's box, e.g. `0.5,0.35`).
Output is video only (no audio). Existing outputs are never overwritten.

To get a GIF straight from AnimatedDrawings instead, give an `OUT` ending in `.gif`.

## Make your own character

1. Prepare an image of the character, standing roughly front-on with arms away from the body: either an RGBA PNG with a transparent background, or a flat green-screen image (`--key green`).
2. Copy `examples/joints-template.json` and fill in the 16 joints as `[x, y]` **pixel coordinates in your source image** (x to the right, y down).
3. Build the annotation and check it:

```powershell
animdraw\venv\Scripts\python.exe make_annotation.py my_char.png my_joints.json my_char --overlay check.png
```

Open `check.png`: bones are magenta lines, joints yellow dots. Move the joints until the skeleton sits inside the body.
`--key auto` (default) uses the alpha channel if the image has real transparency, otherwise keys green.

The joint list and parents (this is what AnimatedDrawings' `char_cfg.yaml` expects):

| joint | parent | | joint | parent |
|---|---|---|---|---|
| root | none | | left_shoulder | torso |
| hip | root | | left_elbow | left_shoulder |
| torso | hip | | left_hand | left_elbow |
| neck | torso | | right_hip | root |
| right_shoulder | torso | | right_knee | right_hip |
| right_elbow | right_shoulder | | right_foot | right_knee |
| right_hand | right_elbow | | left_hip | root |
| | | | left_knee | left_hip |
| | | | left_foot | left_knee |

`left` and `right` are the **character's own** sides: its right arm is on the viewer's left when it faces you
(same as AnimatedDrawings' `char1`). `root` and `hip` normally sit at the same point, in the pelvis.

Then render: `..\venv\Scripts\python.exe ..\..\ad_render.py ..\..\my_char dab ..\..\frames_my_char`.

## Motions and the matching retarget

`ad_render.py` picks the retarget config for each motion (the BVH skeletons differ):

| motion | retarget |
|---|---|
| `dab` | `fair1_ppf` |
| `jesse_dance` | `mixamo_fff` |
| `jumping` | `fair1_ppf` |
| `jumping_jacks` | `fair1_ppf` |
| `wave_hello` | `fair1_ppf` |
| `zombie` | `fair1_ppf` |

Both come from AnimatedDrawings' `examples/config/motion` and `examples/config/retarget`. Wrong pairs give a twisted character.

## Your own motion (Mixamo / Rokoko / mocap BVH)

Instead of a built-in motion name, pass any BVH file:

```powershell
..\venv\Scripts\python.exe ..\..\ad_render.py ..\..\my_char ..\..\frames_mine --bvh C:\path\to\clip.bvh --retarget mixamo_fff --up +y
```

| option | meaning | default |
|---|---|---|
| `--frame-time S` | seconds per BVH frame | the `Frame Time:` line of the file |
| `--start-frame N` / `--end-frame N` | first / last frame used (0-based, inclusive; start < end < frame count) | whole clip |
| `--groundplane-joint NAME` | the BVH joint that touches the ground; must exist in the file | `LeftFoot` (both bundled presets drive the legs from `LeftFoot`/`RightFoot`) |
| `--up +y\|+z` | which BVH axis points up | `+y` (Mixamo, Rokoko); AnimatedDrawings' own CMU/FAIR files use `+z` |
| `--scale F` | BVH units to scene units | `0.005` for `+y` files or `mixamo_fff`, otherwise `0.025`; adjust if the character is too small or large |
| `--retarget NAME\|PATH.yaml` | retarget preset from the AD repo, or your own yaml | `fair1_ppf`; use `mixamo_fff` for Mixamo/Rokoko skeletons |

The BVH must have `LeftShoulder`, `RightShoulder`, `LeftUpLeg`, `RightUpLeg` joints (used to find which way the body faces)
and joint names that match the retarget preset. A motion yaml is written next to the output (`<OUT>.motion.yaml`) and used for the
render, so you can edit it and run again. Bad input (unknown ground joint, start >= end, ...) stops with a clear message before rendering.

## Known limits

- It is a 2D warp of a flat drawing: no head turns, no real depth; limbs that cross the body look flat.
- Feet slide: the BVH root motion is not locked to the ground.
- Anything painted on a body part (a wheel, a prop, a held item) stays attached to that part and moves with it.
- Only the 16-joint humanoid layout is supported by these scripts.

## How it compares

Honest notes, as of December 2026.

**Versus the official [facebookresearch/AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings)**
(MIT; archived 3 September 2025; tested by its authors on macOS Ventura and Ubuntu 18.04):

| | official | this project |
|---|---|---|
| Windows | not a tested platform | runs on Windows 10/11 |
| annotation | automatic, needs TorchServe in Docker | hand-made joints file, no Docker |
| output | MP4 (no alpha) or GIF; the GIF writer clamps frame duration to 20 ms, so 100 fps BVHs such as `jesse_dance` play at half speed; GIF is 256 colours; headless rendering only via OSMesa on Linux | true-fps RGBA PNG frames from a hidden GLFW window |
| extras | none | a compositor (`ad_compose.py`) and a bring-your-own-BVH command line |

- **Other Windows ports:** I found no Windows fork. That search covered forks and README docs only, not every issue thread, so one may exist.
- **Compositor:** upstream has none. General tools (After Effects, Blender, MoviePy) can do the same by hand; this just automates one look.
- **Versus AI video generators (Veo-class models):** this cannot do 3D head turns or relighting. In exchange you get the exact character identity in every frame, deterministic timing, fully offline, free.

## Tests

```powershell
python -m unittest discover -s tests -v
```

They cover the pure parts only (heart sprite, grounding, joints validation, `char_cfg.yaml` structure, overwrite refusal) and need neither AnimatedDrawings nor ffmpeg.

## Credits and licence

Built on [facebookresearch/AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings) by Meta (MIT).
This repository's code is MIT as well; see `LICENSE`.
