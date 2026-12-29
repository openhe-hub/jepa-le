# JEPA’s Last Exam · Sources and reuse

This guide covers the research collection. The download manifest for each release identifies the files available in that version. Several sources appear only in aggregate measurements or in the description of a task. The license for JLE code does not relicense upstream material.

The gallery shows 122 questions. 107 come from a separate set of 108 pilot questions across six domains, and 15 come from the evaluation (PushT, TwoRoom, Craftax and BridgeData V2). Images labelled as schematics are JLE drawings. They explain the task and do not reproduce the original observations. Schematics stand in for KITTI and Minecraft recordings, whose terms do not let us pass the frames on, and for three TUM RGB-D questions in which people walk past the camera. A few other TUM RGB-D frames in the gallery show a person at a desk or at the edge of the view, as recorded in the public dataset. The 1,300 temporal records are counted once per recording or episode, even when both cadence and trajectory tests reuse them.

## Attribution for images and observations

JLE selects temporal windows, changes sampling intervals, resizes or crops images, constructs comparison sets, and encodes previews or arrays. Some tests apply masks or align views. The following credits apply to the resulting imagery wherever used. The original creators do not endorse this benchmark.

| Source and credit | What JLE uses | Terms |
|---|---|---|
| [NOAA and CIRA, TC PRIMED v01r01](https://rammb-data.cira.colostate.edu/tcprimed/products.html) · [Razin, Slocum, Knaff, Brown and Bell, 2023](https://doi.org/10.1175/BAMS-D-21-0052.1) · [National Hurricane Center, HURDAT2](https://www.nhc.noaa.gov/data/) | Storm-centered infrared measurements rendered in false color, overpass times, wind estimates and landfall indicators. JLE produced these modified visualizations and derived comparisons. | [NOAA Open Data Dissemination terms](https://registry.opendata.aws/noaa-nesdis-tcprimed-pds/). Credit NOAA and identify modifications. No NOAA affiliation or endorsement is implied. |
| [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark#license-and-disclaimer) · Saman Motamed, Laura Culp, Kevin Swersky, Priyank Jaini and Robert Geirhos · © 2024 DeepMind Technologies Limited | Selected frames of filmed experiments, synchronized viewpoints and repeated takes. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for non-software materials. |
| [RoboCasa](https://github.com/robocasa/robocasa#license) · Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar and Yuke Zhu, 2024 | Kitchen demonstrations, alternate simulator camera views and rendered gripper-control branches. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for assets and datasets. |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) · Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard and Daniel Cremers, 2012 | Indoor sequences, camera motion and depth-based view overlap. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless the provider specifies an exception. Respect the privacy of people in recordings. |
| [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) · Homer Walke et al., 2023 · [RLDS distribution](https://www.tensorflow.org/datasets/catalog/bridge) | Selected robot demonstrations and action or end-effector measurements. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the data. |

When sharing CC BY material, retain the source credits, license links and change descriptions. Identify any further changes you make. The licenses carry no warranty and do not waive third-party privacy or publicity rights.

## Typeface

The project page uses a subset of [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) under the SIL Open Font License 1.1. The license text is in `docs/FONT_LICENSE.txt` in the code repository.

## Generated experiments

- **Rails** uses two disks and short rails simulated by JLE with [Pymunk](https://www.pymunk.org/) and rasterized using [OpenCV](https://opencv.org/). The two layouts, motion histories, collision tests and endpoint choices are generated from simulation.
- **PushT branches** and **TwoRoom** use new starts, commands and rendered observations in [Stable Worldmodel 0.1.1](https://pypi.org/project/stable-worldmodel/0.1.1/) (MIT). These controlled trials are separate from the PushT expert archive. The [TwoRoom training archive](https://huggingface.co/datasets/quentinll/lewm-tworooms) was used for calibration.
- **Craftax** uses [Craftax 1.7.0](https://pypi.org/project/craftax/1.7.0/), Michael Matthews et al. JLE generates maps, varies the interaction and final position, and tests full, masked or aligned observations. The three panels reuse the same 192 maps. The [upstream MIT notice](https://github.com/MichaelTMatthews/Craftax/blob/main/LICENSE) appears below.

## Sources with separate access conditions

Obtain these sources from the listed providers under their own terms. A reference, score or schematic does not convey permission to redistribute a source recording.

| Source | Scope and terms |
|---|---|
| [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) · Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun | The [provider](https://www.cvlibs.net/datasets/kitti/) specifies [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Noncommercial use and share-alike conditions apply to adapted images. |
| [Argoverse 2](https://www.argoverse.org/av2) · © 2021 Argo AI, LLC | [Terms of use](https://www.argoverse.org/about.html) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Noncommercial use, attribution, share-alike and the prohibition on re-identification apply. |
| [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) · © 2021 Apple Inc. | See the [Apple license](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE) for redistribution, commercial-use conditions and third-party notices. |
| [Physics 101](https://phys101.csail.mit.edu/) · Jiajun Wu et al., 2016 | Filmed physical experiments and ramp comparisons. The project page does not establish a general redistribution license. |
| [Minecraft VPT and BASALT](https://github.com/openai/Video-Pre-Training) | OpenAI’s code license does not grant Minecraft rights. See [Minecraft usage guidelines](https://www.minecraft.net/en-us/usage-guidelines) and the recording provider’s terms. |
| PushT expert recordings and the custom Franka pick demonstration | The exact source copies used for these experiments lack a verified redistribution grant. The [LeWorldModel release](https://huggingface.co/datasets/quentinll/lewm-pusht) of PushT expert data is marked MIT, but we have not confirmed that our copy is the same file. The Franka example belongs only to the pilot. |

## Input guide

This table maps the 37 formal input panels to their source families. A single panel may include multiple licenses. Coverage and download availability are tracked separately.

| Panel names | Sources |
|---|---|
| `speed`, `trajectory` | TC PRIMED, Physics-IQ, PushT expert recordings, TUM RGB-D, Minecraft VPT and KITTI |
| `speed-extra1` through `speed-extra4` and their `trajectory` counterparts | TC PRIMED, BridgeData V2, ARKitScenes, Minecraft VPT/BASALT and Argoverse 2 |
| `speed-extra5`, `speed-wp` and their `trajectory` counterparts | TC PRIMED |
| `speed-phys101`, `trajectory-phys101`, `view-extra1`, `view-extra5`, `view-extra6` | Physics 101 |
| `speed-pusht`, `trajectory-pusht`, `risk` | PushT expert recordings |
| `goal` | TUM RGB-D |
| `goal-arkit1`, `goal-arkit2` | ARKitScenes |
| `view` | Physics-IQ, RoboCasa and KITTI |
| `view-extra7` | Physics-IQ and KITTI |
| `view-extra2`, `view-extra3`, `view-extra4` | Craftax |
| `branches`, `branches-precision` | JLE PushT simulations |
| `rooms`, `rooms-balanced` | JLE TwoRoom simulations |
| `kitchen` | RoboCasa |
| `speed-rails`, `view-rails` | JLE Rails simulations |

## Craftax MIT notice

    Copyright (c) 2024 Michael Matthews

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
