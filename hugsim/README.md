# Evaluating Argus on HUGSIM

Argus runs as an agent of [HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage). Set the garage up first (its
README: the environment, the data, `run_benchmark.py`).

Argus reads both HUGSIM's scene export (for its route goals) and camera images, so the episodes run in the vector
observation mode with `--obs_photos`, which hands over the RGB render of the named cameras beside the export.
`--obs_photos` came with HUGSIM_garage's PR #30 (`52efb72`); use a checkout at or after it.

## Setup

The agent runs in its own Python, with torch (2.1 or later), timm (1.0 or later), Pillow and numpy; HUGSIM's pixi
environment has no timm.

```bash
git clone https://github.com/valeoai/Argus.git
export HUGSIM_AD_ARGUS=$PWD/Argus/hugsim/argus.sh       # closed_loop.py --ad argus launches it
export ARGUS_PYTHON=/path/to/env/bin/python             # a python with torch + timm
PYTHONPATH=$PWD/Argus $ARGUS_PYTHON -m argus.hub download  # the weights and their DINOv2 backbones, once, with internet
```

## Run

The paper's protocol: the 436 scenarios of the current release, HUGSIM's default step (0.25 s, 4 Hz), the official
and realized HD-Scores. From the garage's root:

```bash
export ARGUS_MODEL=argus_dinov2_vitb14                  # Argus+ (or argus_dinov2_vits14)
python run_benchmark.py --agents argus --set official436 --slots 0:2 --out runs/argus \
  -- --obs_mode vector --obs_photos CAM_FRONT CAM_BACK CAM_FRONT_LEFT CAM_FRONT_RIGHT
python aggregate_benchmark.py --out-root runs/argus --set official436 --agents argus
```

The variables are the AlpaSim driver's (`ARGUS_MODEL`, `ARGUS_WEIGHTS`, `ARGUS_FLOW_STEPS` = 10, `ARGUS_SPEED_LIMIT`
= 40), plus `ARGUS_PYTHON` and `HUGSIM_GARAGE` (the garage's root, default the current directory).

## What the agent does

At every simulator step:

- **Cameras.** The policy's four nuPlan cameras are filled from HUGSIM's: `CAM_F0 <- CAM_FRONT`,
  `CAM_B0 <- CAM_BACK` (black on Waymo and KITTI-360, where HUGSIM renders no back camera), `CAM_L0 <- CAM_FRONT_LEFT`,
  `CAM_R0 <- CAM_FRONT_RIGHT`, each stretched from 800 x 450 to 1148 x 672.
- **Ego state.** Speed, commanded acceleration and steering from `info` (HUGSIM's steering is right-positive; the
  lateral acceleration is that of its bicycle model, wheelbase 2.7 m), the box from `info["ego_box"]`.
- **Goals.** The three goals of the scene export, 40, 80 and 120 m ahead along the recorded drive.
- **Plan.** The trajectory head's 10 box-centre poses (0.3 s apart) resampled to HUGSIM's 6 waypoints 0.5 s apart,
  `(right, forward)`, which HUGSIM's iLQR tracks and its HD-Score scores.

HUGSIM's iLQR stops on a 50 ms wall-clock budget, so two runs of one agent drift apart; compare means over the 436
scenarios.

**Check.** On nuScenes scenarios `scene-0013_easy_00` and `scene-0013_extreme_00`, this agent with
`argus_dinov2_vits14` gives the same official and realized HD-Scores as the paper's driver (0.993 / 0.929 and
0.136 / 0.091).
