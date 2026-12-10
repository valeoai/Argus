<div align="center">

# Argus: From Rasterized-Camera Self-Play to Real-Camera Driving

[Yuan Yin](https://yuan-yin.github.io/)<sup>1,\*</sup>, [Elias Ramzi](https://elias-ramzi.github.io/)<sup>1,\*</sup>, [Tuan-Hung Vu](https://tuanhungvu.github.io/)<sup>1</sup>, [Marc Lafon](https://marclafon.github.io/)<sup>1</sup>, [Yihong Xu](https://www.linkedin.com/in/yihong-xu-326285109/)<sup>1</sup>,<br>
[Éloi Zablocki](https://eloiz.github.io/)<sup>1</sup>, [Alexandre Boulch](https://www.boulch.eu/)<sup>1</sup>, [Andrei Bursuc](https://abursuc.github.io/)<sup>1</sup>, [Matthieu Cord](https://cord.isir.upmc.fr/)<sup>1,2</sup>

<sup>1</sup>valeo.ai, Paris, France · <sup>2</sup>Sorbonne Université, CNRS, ISIR, Paris, France · <sup>\*</sup>Equal contribution

*Driving learned by reinforcement learning in simulation, carried to real cameras.*

**[Paper](https://arxiv.org/abs/2611.37876) · [Project page](https://valeoai.github.io/Argus) · [Videos](https://valeoai.github.io/Argus#videos)**

<img src="https://valeoai.github.io/Argus/assets/img/teaser.png?v=2" width="96%" alt="Argus: the same right turn planned by Argus-Raster on a raster twin and by Argus on the real camera frame, AlpaSim PAI score against hours of camera data, and closed-loop scores of Argus+ against the best camera planners on four benchmarks.">

</div>

## Abstract

Self-play reinforcement learning (RL) in simulation lets driving scale with compute rather than with logged human data, but learning from scratch takes billions of steps, so observations must be cheap to render. Rasterized camera views show what driving mostly depends on, the road, lanes, road users, and traffic lights, at a fraction of the cost of realistic images, and through a pretrained image encoder such as DINOv3, a real camera image resembles its raster.

We present **Argus**, a camera policy that inherits all of its driving skills from *Argus-Raster*, a raster policy trained by self-play, interleaved toward the end of its training with single-agent PPO in logged scenes. Only its pretrained image encoder is aligned: it learns to match *Argus-Raster*'s features on a raster twin of the scene, drawn from the perception labels that driving datasets provide. Its driving comes from 5M hours of RL in simulation, so Argus needs little camera data. It learns to see from 25 hours of reconstructed camera views of driving scenes. Even with only 2.2 hours of such views, it scores above a strong camera planner trained on 1,800 hours of driving on AlpaSim PAI. We test Argus and *Argus+*, a version with a larger image backbone, in closed loop on four benchmarks: AlpaSim, HUGSIM, NavSafe-∞, and Odyssey.

## How Argus works

<div align="center">
<img src="https://valeoai.github.io/Argus/assets/img/overview.png?v=2" width="96%" alt="Overview. Step 1: Argus-Raster learns to drive by self-play RL in simulation; a raster encoder E and a driving head H turn rendered raster views into actions, a value and a trajectory. Step 2: Argus replaces the encoder with DINOv3 + LoRA (B) and an adapter (A) that read real camera views; during alignment only, they learn to match E's scene summary on a raster twin of the scene and the actions and value of the frozen head H.">
</div>

**1 · Argus-Raster.** One policy drives every vehicle, cyclist and pedestrian from rendered raster views. A raster encoder *E* summarizes the views, and a driving head *H*, shared across camera rigs, outputs actions, a value and a trajectory. It learns by self-play RL from rewards over 5M hours of driving, then extended to logged traffic.

**2 · Argus.** Each real camera view gets a raster twin, read by the frozen Argus-Raster. Only the encoder is replaced: *B* (DINOv3 + LoRA) and an adapter *A* learn to match the scene summary, then the actions and value. The result drives from real cameras, with all of its driving learned in simulation.

The [project page](https://valeoai.github.io/Argus) plays this figure as a step-by-step explainer.

## Driving examples

<div align="center">
<a href="https://valeoai.github.io/Argus#videos"><img src="https://valeoai.github.io/Argus/assets/img/thumbs/normal_1_poster.jpg?v=2" width="60%" alt="A closed-loop drive of Argus through a roundabout: the front camera on top, the four side cameras below, and the trajectory Argus plans drawn on the road."></a>
</div>

Closed-loop drives of Argus in AlpaSim, on PAI validation scenes reconstructed with NuRec, are on the [project page](https://valeoai.github.io/Argus#videos): each clip shows the five camera views the policy receives and the trajectory it plans from them, with passes and failures.

## Released models and evaluation

Two Argus policies, aligned from DINOv2 backbones with the paper's recipe and data. Each drives with its trajectory
head, from either camera rig it was aligned on, named at each call: the five PhysicalAI-AV cameras of AlpaSim's PAI
track (`"pai"`), or the nuPlan rig's front, back, left and right cameras (`"nuplan"`, also used on HUGSIM). The two
rigs share every weight but a few camera-indexed ones (ray codes, per-camera adapter slots).

| Model | Image backbone | Weights (+ DINOv2's) |
|---|---|---|
| `argus_dinov2_vits14` | DINOv2 ViT-S/14 (reg4) | 77 MB (+ 88 MB) |
| `argus_dinov2_vitb14` (Argus+) | DINOv2 ViT-B/14 (reg4) | 93 MB (+ 346 MB) |

`argus_dinov2_vitb14` is the paper's Argus+. `argus_dinov2_vits14` is **not** the paper's default Argus, whose backbone
is DINOv3 ViT-S/16: it is the same recipe from DINOv2 ViT-S/14, so do not expect the paper's "Argus" rows from it.

### Usage

```python
import torch

policy = torch.hub.load("valeoai/Argus", "argus_dinov2_vitb14").cuda()
out = policy(images, ego, conditioning, rig="nuplan")  # images (B, 4, 3, 672, 1148) uint8, policy.cameras["nuplan"] order
out = policy(images, ego, conditioning, rig="pai")     # images (B, 5, 3, 672, 1148) uint8, policy.cameras["pai"] order
out["plan"]                                            # (B, 10, 3): box-centre poses (x, y, yaw), 0.3 s apart, ego frame
```

[`argus/inputs.py`](argus/inputs.py) builds the inputs (`prepare_image`, `ego_features`, `conditioning_features`,
`route_goals`) and documents each of them. Without internet (a cluster's compute node): run
`python -m argus.hub download` once where there is (the checkpoints and their DINOv2 weights, into torch hub's cache
or `$ARGUS_CACHE`).

The weights are assets of this repository's GitHub release, downloaded and checked (SHA-256) on first use. They hold
what the alignment trained (LoRA adapters, scene tokens, adapter, heads): the DINOv2 weights, which it left untouched,
are timm's, downloaded from the Hugging Face hub at a pinned revision and checked the same way.

Requirements: Python 3.9+, `torch` 2.1+, `timm` 1.0+, `safetensors`, `Pillow` and `numpy` (`pip install -r requirements.txt`);
the AlpaSim driver adds [`requirements-alpasim.txt`](requirements-alpasim.txt), and the tests
[`requirements-test.txt`](requirements-test.txt).

### Closed-loop scores

Scores of the released weights, run with this repository's drivers, next to the paper's:

| Model | AlpaSim PAI | AlpaSim nuPlan | NavSafe-∞ DS | NavSafe-∞ SR | Odyssey NR | Odyssey R |
|---|---|---|---|---|---|---|
| `argus_dinov2_vits14` | 85.2 | 96.1 | 79.5 | 71.9 | 46.7 | 51.0 |
| *in the paper* | 84.3 | 96.2 | – | – | – | – |
| `argus_dinov2_vitb14` (Argus+) | 87.8 | 96.0 | 79.3 | 73.6 | 49.4 | 53.6 |
| *in the paper* | 87.3 | 96.1 | 78.9 | 72.9 | 49.0 | 53.4 |

| Benchmark | Protocol | How to run |
|---|---|---|
| **AlpaSim** (PAI, nuPlan) | corridor-fixed scorer, AlpaSim's linear MPC, one rollout; on nuPlan, with the route fix | [`alpasim/README.md`](alpasim/README.md), through [Alpasim_garage](https://github.com/valeoai/Alpasim_garage) |
| **NavSafe-∞** | driving score (DS) and success rate (SR, %), 280 scenarios, mean of 3 evaluation seeds | [`navsafe/README.md`](navsafe/README.md), as a [NavSafe-∞](https://github.com/VAIL-UCLA/NavSafe-infty) policy |
| **Odyssey** | route driving score in non-reactive (NR) and reactive (R) traffic, 100 scenes, one run | [`odyssey/README.md`](odyssey/README.md), as an [Odyssey](https://github.com/SNU-ADR/Odyssey) planner |
| **HUGSIM** | no scores listed here | [`hugsim/README.md`](hugsim/README.md), through [HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage) |

## Citation

```bibtex
@article{yin2026argus,
  title         = {Argus: From Rasterized-Camera Self-Play to Real-Camera Driving},
  author        = {Yin, Yuan and Ramzi, Elias and Vu, Tuan-Hung and Lafon, Marc and Xu, Yihong
                   and Zablocki, {\'E}loi and Boulch, Alexandre and Bursuc, Andrei and Cord, Matthieu},
  year          = {2026},
  journal       = {arXiv preprint arXiv:2611.37876},
  eprint        = {2611.37876},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

- **Code**: Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Valeo. See [NOTICE](NOTICE).
- **Model weights** (`argus_dinov2_vits14.pth`, `argus_dinov2_vitb14.pth`): Apache License 2.0. They were trained
  with third-party data, the NVIDIA [PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
  and [PhysicalAI-Autonomous-Vehicles-NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
  datasets and [nuPlan](https://www.nuscenes.org/nuplan) (Motional), whose terms may restrict their use.
- **Image backbones**: DINOv2 (Meta), Apache License 2.0, downloaded from the Hugging Face Hub at run time and not
  redistributed here. The Argus checkpoints contain parameters trained on top of DINOv2.
- **Dependencies** are installed from PyPI under their own licences.
  On Linux, PyTorch's CUDA build installs NVIDIA libraries whose licences prohibit use in life-critical systems
  without a separate agreement with NVIDIA.
- **Simulators and evaluation data** (AlpaSim, NuRec, nuPlan, HUGSIM, Odyssey, NavSafe-∞ and the datasets their scenes
  are built from) come with their own licences and terms.

**Intended use.** Argus is research software for closed-loop simulation. It is not designed, tested or approved for
operating, or assisting the operation of, a real vehicle.

Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

Argus and the Argus model weights (the "Materials") are research artefacts provided by Valeo "AS IS", without
warranties or conditions of any kind, express or implied, including warranties of title, non-infringement,
merchantability, fitness for a particular purpose, accuracy or safety.

**Not a Valeo product.** Argus is a research project. It is not an official Valeo product, and Valeo does not offer
support or maintenance for it.

**Not for vehicle use.** The Materials were developed and evaluated only in closed-loop simulation. They are not
designed, tested, validated or approved for operating, or assisting the operation of, any real vehicle, or for any
application whose failure could cause injury, death or damage to property. You must not use them for such purposes.

**Third-party terms.** The Materials rely on third-party software, models and data governed by their own licences and
terms, listed in this README's License section and in [NOTICE](NOTICE). Some of those terms restrict commercial use,
redistribution or use in vehicles. You are responsible for obtaining any rights you need and for complying with those
terms. Nothing in this repository grants rights in third-party materials. In particular, the NVIDIA CUDA and cuDNN
libraries installed with PyTorch may not be used in life-critical systems without a separate agreement with NVIDIA.

**No endorsement.** References to NVIDIA, Motional, Waymo, Meta or other third parties do not imply their
endorsement.

**Limitation of liability.** To the maximum extent permitted by applicable law, Valeo and its contributors shall not
be liable for any direct, indirect, incidental, special, exemplary or consequential damages arising from the use of,
or inability to use, the Materials, even if advised of the possibility of such damages. Nothing in this disclaimer
limits liability that cannot be limited under applicable law.

