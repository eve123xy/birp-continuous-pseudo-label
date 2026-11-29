# Continuous Foundation Guided Pseudo Label Weighting for Breast Ultrasound Domain Adaptation

> Instead of a hard accept or reject gate, every target pixel gets a **continuous reliability weight** computed from how certain a frozen ultrasound foundation prior is and how much it agrees with an EMA teacher.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Unsupervised%20Domain%20Adaptation-0A9EDC?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Breast%20Ultrasound-ff69b4?style=flat-square)

**Authors:** Xinyu Fan\* and Xinyi (Eve) Li\*, New York University
<br><sub>\* Equal contribution</sub>

## Overview

Breast ultrasound segmentation models lose accuracy when moved to a new hospital or scanner. We adapt a TransUNet student from a labeled source domain to an unlabeled target domain using two teachers:

* an **EMA teacher** (a moving average copy of the student), which provides pseudo labels on target images, and
* a **frozen AutoSAMUS prior**, an independently trained ultrasound segmentation model that is used **only during adaptation**. Inference runs a single network.

## Method

For each target pixel, let `p` be the EMA teacher's foreground probability and `q` the frozen prior's foreground probability:

```
certainty   c = clamp(2 · |q − 0.5|, 0, 1)
agreement   a = clamp(1 − |p − q|,   0, 1)
weight      w = 0.5 + 0.5 · c · a
```

The weight `w` scales both the pixel wise cross entropy and the foreground Dice term of the pseudo label loss. Pixels where the prior is confident **and** agrees with the teacher count fully. Uncertain or conflicting pixels still contribute, but only at half weight, so no pixel is thrown away.

<p align="center">
<sub>Pipeline: source images → supervised loss &nbsp;|&nbsp; target images → EMA teacher (p) + frozen AutoSAMUS (q) → weight w → weighted pseudo label loss → student</sub>
</p>

### Compared Variants

| Variant | Description | Where |
| :--- | :--- | :--- |
| **Continuous agreement (ours)** | `w = 0.5 + 0.5 · c · a` | `method/pilot/wrapper.py`, `ablations/external_soft_agreement_*` |
| Selective BiRP | Binary bidirectional reliability gate | `--pseudo_mode bidir` |
| All pixel EMA | EMA pseudo labels with no prior | `--pseudo_mode ema_all` |
| Hard prior | Direct thresholded AutoSAMUS pseudo labels | `--pseudo_mode hard_prior`, `ablations/external_hard_prior_*` |
| Foreground weight floor | Minimum weight on foreground pixels | `ablations/exploratory_variants_*` |
| Certainty only / agreement only | `w = 0.5 + 0.5 · c` and `w = 0.5 + 0.5 · a` | component ablations |

## Datasets

We use five public breast ultrasound datasets: **BUSI, BUS-BRA, BrEaST, OASBUD and BUS-UCLM**.

This repo contains **no images, labels or model weights**. Please download each dataset from its official source and follow its license. The `protocols/` folder holds only file name lists and split manifests, so our exact train, adaptation, validation and test splits can be rebuilt:

| Protocol | Source | Targets |
| :--- | :--- | :--- |
| `patient_protocol_v1` | BUSI (patient level split) | |
| `reverse_protocol_v1` | BUS-BRA | BrEaST, BUSI, BUS_UC, BUS-UCLM |
| `external_grouped_v1` | | BrEaST (grouped external test) |

## Installation

```bash
git clone https://github.com/eve123xy/birp-continuous-pseudo-label.git
cd birp-continuous-pseudo-label

conda create -n birp python=3.9 -y
conda activate birp
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r third_party/samus_for_3d/requirements.txt
```

You will also need:

* TransUNet ImageNet weights `R50+ViT-B_16.npz` from [TransUNet](https://github.com/Beckschen/TransUNet)
* An AutoSAMUS checkpoint from [SAMUS](https://github.com/xianlin7/SAMUS). Please check its license and access terms first.

## Usage

**1. Prepare data.** Download the datasets into `./data/` so they match the manifests in `protocols/`, then build the cached tensors:

```bash
python method/repro/make_cache_busi.py
python method/repro/make_cache_breast.py
python method/repro/make_cache_uclm.py
python method/repro/make_cache_oasbud.py
```

**2. Configure.** Copy a template from `configs/` and fill in the placeholders `<DATA_ROOT>`, `<AUTOSAMUS_ROOT>`, `<AUTOSAMUS_CKPT_PATH>` and `<BIRP_ROOT>`.

**3. Check determinism.** Run the preflight check first. Training stops if the environment or inputs do not match.

```bash
python method/repro/preflight.py
```

**4. Train.**

```bash
python method/repro/train_repro.py \
    --source_root   ./data/reverse_protocol_v1/busbra_source \
    --target_root   ./data/reverse_protocol_v1/targets/busi/dev \
    --tgt_splits    ./data/reverse_protocol_v1/targets/busi/adapt_train.txt \
    --busbra_root   ./data/reverse_protocol_v1/targets/busi \
    --autosamus_root third_party/samus_for_3d \
    --autosamus_ckpt <AUTOSAMUS_CKPT_PATH> \
    --output_dir    ./runs/busbra_to_busi \
    --pseudo_mode   bidir
```

To run the continuous agreement rule and all matched controls together, use `method/pilot/runner.py`. On a Slurm cluster, use the files in `sbatch_templates/` and `ablations/*/*.sbatch`.

**5. Evaluate.**

```bash
python method/repro/evaluate_selected.py
python method/repro/summarize.py
```

Metrics include Dice, IoU and boundary metrics (`method/repro/boundary_metrics.py`).

## Repository Structure

```
.
├── method/
│   ├── repro/          # main trainer, data caching, preflight, evaluation, summaries
│   ├── pilot/          # continuous agreement wrapper and full comparison runner
│   └── legacy/         # TransUNet student network and the original hard prior trainer
├── ablations/          # hard prior, soft agreement and weight floor variants
├── configs/            # per domain training templates
├── protocols/          # split manifests and file lists (no images)
├── sbatch_templates/   # Slurm job templates
└── third_party/
    └── samus_for_3d/   # AutoSAMUS / SAMUS model code (MIT)
```

## Acknowledgements

This project builds on:

* [SAMUS](https://github.com/xianlin7/SAMUS) by Xian Lin et al. (MIT License, included in `third_party/samus_for_3d/`)
* [TransUNet](https://github.com/Beckschen/TransUNet) by Chen et al. (Apache 2.0, used in `method/legacy/networks/`)
* [Segment Anything](https://github.com/facebookresearch/segment-anything) by Meta AI

## License

Third party code keeps its original license. The rest of the code is released for research and reference. For any other use, please contact the authors.

## Contact

Xinyi (Eve) Li · [GitHub](https://github.com/eve123xy) · [Website](https://eve123xy.github.io/eveli-website/)
