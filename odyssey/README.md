# Evaluating Argus on Odyssey

Argus runs as an [Odyssey](https://github.com/SNU-ADR/Odyssey) planner: an agent config (`argus.yaml`) whose adapter
(`argus_odyssey.py`) loads the released policy in Odyssey's planner interpreter. Set Odyssey up first (its
`docs/installation.md`: the environments, the assets, the 100 scenes), and check it with one of its own agents.

## Setup

Odyssey's planner environment (`ODYSSEY_PLANNER_PY`: Python 3.9, torch 2.7, timm 1.0) runs Argus as it is; nothing is
installed into it. Download the weights and their DINOv2 backbones once, where there is internet:

```bash
git clone https://github.com/valeoai/Argus.git
PYTHONPATH=$PWD/Argus $ODYSSEY_PLANNER_PY -m argus.hub download      # into torch hub's cache, or $ARGUS_CACHE
export ARGUS_WEIGHTS=$($ODYSSEY_PLANNER_PY -c "import torch; print(torch.hub.get_dir())")/checkpoints/argus_dinov2_vitb14.pth
```

`ARGUS_WEIGHTS` names the checkpoint the agent config loads (`model.checkpoint`): `argus_dinov2_vitb14.pth` (Argus+)
or `argus_dinov2_vits14.pth`. On a node without internet, the DINOv2 backbones are read from the same cache (keep
`TORCH_HOME` or `ARGUS_CACHE` as it was at the download). `ARGUS_FLOW_STEPS` (default 10) and `ARGUS_SPEED_LIMIT`
(default 40) are read by the adapter.

## Run

From Odyssey's root, as for its own agents (its `docs/getting_started.md`):

```bash
export AGENT_CONFIG=/path/to/Argus/odyssey/argus.yaml
python -m odyssey_runtime check --agent $AGENT_CONFIG                         # config, model build, one synthetic step
GPUS=0 bash OdysseyBenchmark/scripts/run_evaluation_debug.sh                  # three scenes, 40 steps: the pipeline runs
GPUS=0,1,2,3 bash OdysseyBenchmark/scripts/run_evaluation_multi.sh            # the benchmark: 100 scenes x {nr, r}
python OdysseyBenchmark/tools/merge_results.py -f experiments/simulation/eval_argus
```

The benchmark is the 100 scenes in each traffic mode (`nr`: log replay, `r`: IDM), two sheets of RouteDS, about 50
GPU-hours. Odyssey's renderer and Fixer differ slightly across GPU types, and closed loop amplifies it: compare runs on
one GPU type, and report it.

## What the planner does

At every 0.1 s tick, from what Odyssey gives every navsim agent (no map, no other road user):

- **Cameras.** nuPlan's `CAM_F0`, `CAM_B0`, `CAM_L0`, `CAM_R0` at the tick, Odyssey's renders (1920 x 1080, after its
  Fixer), each stretched to 1148 x 672.
- **Ego state.** Speed and longitudinal acceleration from navsim's ego status; the yaw rate is the lateral
  acceleration Odyssey injects (`v_x * omega`) over the speed (0 below 0.5 m/s), from which the steering is estimated as
  on AlpaSim; nuPlan's Pacifica (5.176 m x 2.297 m) as the box; a speed limit of 40 m/s.
- **Goals.** Three goals 40, 60 and 80 m ahead along Odyssey's SD route (`route_centerline`, 120 m ahead), as on
  AlpaSim. The agent config declares `navigation: {driving_command: false, sd_route: features}`: the route is read, the
  command is not.
- **Plan.** The trajectory head's 10 box-centre poses, 0.3 s apart, become rear-axle poses in the rear-axle frame
  (`argus.geometry.rear_axle_plan`, as on AlpaSim), Odyssey's action (`output: {plan_dt: 0.3, shape: [10, 3]}`), which
  it resamples to 0.1 s and tracks with its own controller.
