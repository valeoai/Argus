# Evaluating Argus on AlpaSim

Argus runs as a driver of [Alpasim_garage](https://github.com/valeoai/Alpasim_garage), which runs the AlpaSim E2E
Challenge evaluation (both tracks, PAI and nuPlan) on a SLURM cluster without Docker. Set the garage up first
(its README: sections 3 to 7), then add this driver.

## Setup

In the garage's env (`micromamba activate alpasim`), which already has torch and timm:

```bash
git clone https://github.com/valeoai/Argus.git && cd Argus
export ALPASIM_GARAGE=/path/to/Alpasim_garage
# the weights and their DINOv2 backbones, once, on a node with internet (compute nodes run offline):
PYTHONPATH=$PWD python -m argus.hub download            # both models, into torch hub's cache (or $ARGUS_CACHE)
```

## Run

The paper's settings are AlpaSim's **linear MPC** (`controller=default`; the garage's default is the challenge's
nonlinear MPC) and, on PAI, the ego hood (the garage's default):

```bash
export WIZARD_OVERRIDES="controller=default"
export ARGUS_MODEL=argus_dinov2_vitb14                 # Argus+ (or argus_dinov2_vits14)

# one scene, with a video (on a GPU node)
bash $ALPASIM_GARAGE/run_eval.sh $PWD/alpasim/argus.sh dev
TRACK=pai bash $ALPASIM_GARAGE/run_eval.sh $PWD/alpasim/argus.sh dev

# full evaluations, sharded over nodes (from a login node)
bash $ALPASIM_GARAGE/slurm/submit.sh $PWD/alpasim/argus.sh 2 argus_navtest
TRACK=pai SCENE_LIST=$ALPASIM_GARAGE/configs/pai_scenes/nurec_curated_val.yaml \
  bash $ALPASIM_GARAGE/slurm/submit.sh $PWD/alpasim/argus.sh 8 argus_pai_val --time=03:00:00
```

The scores land in `runs/<RUN>/metrics.txt` of the garage, as for its own drivers.

Before the first sharded nuPlan run, render one scene (`run_eval.sh ... dev`): the MTGS renderer JIT-compiles gsplat's
kernels for its own arch list on first use, and several shards compiling them at once on a cold cache can leave the
renderers without them (every rollout then fails with `'NoneType' object has no attribute 'spherical_harmonics_fwd'`).

**Check.** On the garage's 100-scene quick check (`SCENE_LIST=configs/nuplan_scenes/navtest_part001.yaml`, one H100
node, 9 min), Argus+ scores 98.2 (99 passes, no at-fault collision, no off-road), against 88.5 for DrivoR and 90.7
for Latent TransFuser in the garage's README; and its first PAI validation scene of each of 4 shards scores 100.

| Variable | Default | |
|---|---|---|
| `ARGUS_MODEL` | `argus_dinov2_vitb14` | `argus_dinov2_vitb14` (Argus+) or `argus_dinov2_vits14` |
| `ARGUS_WEIGHTS` | the release's, from the cache | a local checkpoint file instead |
| `ARGUS_FLOW_STEPS` | 10 | Euler steps of the trajectory head (the paper's: 10) |
| `ARGUS_SPEED_LIMIT` | 40 | the speed limit the policy reads, m/s (AlpaSim sends none; the paper's: 40) |
| `ARGUS_LOG` | `<driver log dir>/argus_decisions.jsonl` | one JSON line per decision (action, value, goals, timing) |

## What the driver does

At every `drive` call (every 0.1 s on PAI, every 0.5 s on nuPlan, the force-GT warm-up included):

- **Cameras.** On PAI, the five f-theta cameras but the tele (`camera_front_wide_120fov`,
  `camera_cross_left_120fov`, `camera_cross_right_120fov`, `camera_rear_left_70fov`, `camera_rear_right_70fov`); on
  nuPlan, `CAM_F0, CAM_B0, CAM_L0, CAM_R0`. The rig is read off the session's cameras. Each image is stretched to
  1148 x 672 (Pillow, default filter).
- **Ego state.** Speed, longitudinal acceleration and yaw rate from the runtime's dynamic state (the lateral
  acceleration is `v * yaw_rate`, the steering angle that of a bicycle with a wheelbase of 0.6 x the car's length),
  and the car's box from the session.
- **Goals.** Three goals 40, 60 and 80 m ahead of the ego along AlpaSim's route. The route the runtime sends starts
  about 40 m ahead, so the driver keeps each route joined to the previous one (when it starts within 5 m of it),
  trimmed 30 m behind the ego.
- **Plan.** The trajectory head's 10 poses of the box centre, 0.3 s apart (3 s), become rear-axle poses (the tractrix
  of the centre path), anchored at the call's pose and sampled at 10 Hz, which AlpaSim's controller tracks.

## Differences from the paper's runs

The paper's numbers come from a private harness that drives the same network (checked to 4e-6 on its logits and
plans), with two differences that this public driver does not reproduce:

- **nuPlan route fix.** On 10 navtest scenes AlpaSim's route generator folds the route back on itself and the
  runtime stops before any decision ("route folds back on itself", scored 0 for every driver, garage README section
  11). The paper rebuilt those 10 routes with the ego's recorded yaw: Argus+ scores 96.1 on navtest with that fix and
  95.5 without it. The garage runs the same fix with `ROUTE_FIX=yaw` (since 5fd1e27); Argus+ then drives
  the 10 scenes (90.0 on them). It is not the challenge's protocol.
- **Route extension and goal height.** The harness extended AlpaSim's route along the HD map's lanes and took the
  goals' height from the map's ground. This driver uses the route as sent (a goal past its end sits on its end) and
  puts the goals at the ego's height. It changes a goal only near the end of a route or on slopes.

Renderings also differ slightly between GPU types (garage README, section 15), and the PAI scores vary by about
±0.5 point between full runs.
