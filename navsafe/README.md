# Evaluating Argus on NavSafe-∞

Argus runs as a [NavSafe-∞](https://github.com/VAIL-UCLA/NavSafe-infty) policy adapter, `--model-type argus`
(`argus_navsafe.py`), which NavSafe's evaluator finds through the `navsafe.policies` entry point of
`argus_navsafe-0.dist-info`: nothing is installed into NavSafe's environment. Set NavSafe up first (its
`docs/installation.md` and `docs/navsafe_eval.md`: the environment, the renderer, the 280 scenarios), and check it with
one of its own policies.

NavSafe's evaluator runs on NVIDIA Isaac Sim, which starts only once NVIDIA's Isaac Sim EULA is accepted, and renders
with NVIDIA's NuRec renderer image (NRE, from NGC), under NVIDIA's terms. Isaac Sim, NRE, NavSafe itself and its dataset
each come under their own licences and terms, which you accept when you set them up; nothing in this repository grants
rights in them.

## Setup

NavSafe's environment (Python 3.12, torch 2.10, timm 1.0) runs Argus as it is. Put this repository and this directory
on the evaluator's `PYTHONPATH` (inside its container, if it runs in one), and download the weights and their DINOv2
backbones once, where there is internet:

```bash
git clone https://github.com/valeoai/Argus.git
export PYTHONPATH=$PWD/Argus:$PWD/Argus/navsafe${PYTHONPATH:+:$PYTHONPATH}
python -m argus.hub download       # with NavSafe's python: into torch hub's cache, or $ARGUS_CACHE
```

`--checkpoint` is a model name, `argus_dinov2_vitb14` (Argus+) or `argus_dinov2_vits14`, taken from that cache, or the
path of a release checkpoint file. `ARGUS_FLOW_STEPS` (default 10) and `ARGUS_SPEED_LIMIT` (default 40) are read by the
adapter.

## Run

NavSafe's benchmark protocol (semi-reactive traffic, LQR tracking, a 120 s route budget, 8 warm-up frames, contact
termination, the harmonizer on), on all 280 scenarios, once per evaluation seed:

```bash
for seed in 0 1 2; do
  NAVSAFE_EVAL_SEED=$seed NAVSAFE_OUT_ROOT=output/argus_seed$seed navsafe benchmark argus argus_dinov2_vitb14
done
```

Each run directory's `report.{md,tsv,json}` gives the driving score and the success rate; the paper reports their mean
over the three seeds. One scenario by hand, with a renderer already running: `navsafe eval --model-type argus
--checkpoint argus_dinov2_vitb14 ...` (NavSafe's `docs/navsafe_eval.md`, "Existing renderer").

## What the policy does

At each policy call (frames 0 and 5 of the warm-up, then every 0.5 s from the hand-off), from what NavSafe gives every
policy (no map, no other road user, no route):

- **Cameras.** nuPlan's `CAM_F0`, `CAM_B0`, `CAM_L0`, `CAM_R0`, NavSafe's renders, converted to RGB and cropped to
  navsim's aspect as NavSafe's own adapters do, each stretched to 1148 x 672.
- **Ego state.** Speed and longitudinal acceleration (the evaluator's velocity and acceleration in the ego's frame),
  the yaw rate (its angular velocity), from which the steering is estimated as on AlpaSim; nuPlan's Pacifica (5.176 m x
  2.297 m) as the box; a speed limit of 40 m/s.
- **Goals.** NavSafe gives no route, so the three goals (40, 60 and 80 m ahead, as on AlpaSim) lie on a route built from
  its next waypoint and its driving command (`argus.geometry.command_route`): through the waypoint, then straight on, or,
  from a left or right command on, an arc of 15 m radius until 90 degrees from the heading the command began at.
- **Plan.** The trajectory head's 10 box-centre poses, 0.3 s apart (NavSafe's ego pose is its box centre), sent as
  `[lateral, forward]` waypoints every 0.3 s over 3 s, which NavSafe executes as any sensor policy's plan.
