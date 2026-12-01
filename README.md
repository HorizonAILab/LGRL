# LGRL

[Label-Guided Representation Learning for Incomplete Multi-View Multi-Label Classification](https://proceedings.mlr.press/v306/li26cg.html)  
Yang Li, Quanjiang Li, and Tingjin Luo · ICML 2026

## Run

```bash
python -m pip install -r requirements.txt
python train.py --dataset corel5k_six_view --seed 1 --device cuda:0
python evaluate.py --dataset corel5k_six_view --seed 1 --device cuda:0
```

Use a CUDA-enabled PyTorch build with `--device cuda:N`. Select `--device cpu` for CPU or `--device auto` for automatic selection. The bundled Corel5k Index files use seeds 1, 2, and 3.

Additional datasets use the same MAT schema under `data/<dataset>.mat` and `Index/<dataset>/<dataset>_label_missing_rate_<lmr>_feature_missing_rate_<fmr>_seed_<seed>.mat`. Select the dataset with `--dataset` and the split with `--label-missing-rate`, `--feature-missing-rate`, and `--seed`. Both rates default to 0.5. Use the same options for training and evaluation. The `--data` and `--index` flags accept paths directly.
