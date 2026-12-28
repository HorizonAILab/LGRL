# LGRL · ICML 2026

**Label-Guided Representation Learning for Incomplete Multi-View Multi-Label Classification**

Yang Li<sup>∗</sup>, Quanjiang Li<sup>∗</sup>, Tingjin Luo<br>
<sup>∗</sup> Equal contribution

[Paper](https://proceedings.mlr.press/v306/li26cg.html) · [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26cg/li26cg.pdf) · [OpenReview](https://openreview.net/forum?id=cY2nPckqzQ) · [Quick start](#quick-start) · [Citation](#citation)

Official PyTorch implementation of **LGRL** for incomplete multi-view multi-label classification.

## Overview

**How can partial labels help a model combine incomplete views?** LGRL learns a prototype for each category from the observed annotations. These prototypes guide representation learning and act as Bayesian priors when the model combines the available views for each category. At inference, the model uses only the observed views and their mask.

[![LGRL framework showing the semantic-informed mixture prior, task-relevant representation learning and Bayesian fusion with category-specific posteriors](assets/framework.png)](assets/framework.png)

*Figure 1. Overview of LGRL. [Original figure in the ICML paper, page 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26cg/li26cg.pdf#page=3).*

## Quick start

The repository includes [six-view Corel5k features](data/) and [three fixed splits](Index/corel5k_six_view/) with 50% missing views and 50% missing training labels. No separate data download is needed.

Run the following commands in a fresh Python 3.10+ environment.

```bash
git clone https://github.com/HorizonAILab/LGRL.git
cd LGRL
python -m pip install -r requirements.txt
python train.py --dataset corel5k_six_view --seed 1 --device auto
python evaluate.py --dataset corel5k_six_view --seed 1 --device auto
```

`--device auto` selects CUDA when available and CPU otherwise. Use `--device cpu` to run on CPU or `--device cuda:0` to select a GPU with a CUDA-enabled PyTorch installation.

### Evaluation

Training selects `best.pt` by validation average precision (AP). The evaluation command writes the results to `runs/corel5k_six_view/label_0.5_feature_0.5/seed_1/test.json`.

| Field | Meaning |
| --- | --- |
| `test.AP` | AP on the held-out test set |
| `checkpoint_validation.AP` | Validation AP used to select the checkpoint |

To evaluate all three splits, repeat both commands with `--seed 2` and `--seed 3`. Report the mean and standard deviation of the three test scores.

## Other datasets

Follow the Corel5k MAT format in [MLdateset.py](MLdateset.py). The data file contains a cell array of view matrices (`X`) and a binary sample-by-label matrix (`label`). The split file contains zero-based sample indices, view masks for training, validation and testing, and a training label mask (`label_M`).

```text
data/<dataset>.mat
Index/<dataset>/<dataset>_label_missing_rate_<lmr>_feature_missing_rate_<fmr>_seed_<seed>.mat
```

Use matching `--dataset`, `--label-missing-rate`, `--feature-missing-rate` and `--seed` options for training and evaluation. Both rates default to 0.5. To specify files directly, pass `--data` and `--index`.

## Citation

```bibtex
@inproceedings{pmlr-v306-li26cg,
  title     = {Label-Guided Representation Learning for Incomplete Multi-View Multi-Label Classification},
  author    = {Li, Yang and Li, Quanjiang and Luo, Tingjin},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {67904--67927},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/li26cg.html}
}
```
