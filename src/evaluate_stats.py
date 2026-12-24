"""10-Model Statistical Evaluation for FishEye-Seg.

Evaluates all 10 architecture/backbone configurations on the stratified test split (n = 254),
computing:
  - Mean, Std, Median, and 95% bootstrap confidence intervals (1,000 resamples)
  - Shapiro-Wilk normality tests
  - Friedman omnibus test (preserving friedman_stat and friedman_p separately)
  - All 45 pairwise Wilcoxon signed-rank tests with Benjamini-Hochberg FDR correction
"""

import argparse
import itertools
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from scipy.stats import shapiro, friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
import segmentation_models_pytorch as smp

from train import FishEyeDataset, make_stratified_splits, compute_metrics

ALL_10_MODELS = [
    ("U-Net ResNet-34", "Unet", "resnet34", "unet_resnet34_bce"),
    ("U-Net ResNet-101", "Unet", "resnet101", "unet_resnet101_bce"),
    ("FPN ResNet-34", "FPN", "resnet34", "fpn_resnet34_bce"),
    ("FPN ResNet-101", "FPN", "resnet101", "fpn_resnet101_bce"),
    ("DeepLabV3 ResNet-34", "DeepLabV3", "resnet34", "deeplabv3_resnet34_bce"),
    ("DeepLabV3 ResNet-101", "DeepLabV3", "resnet101", "deeplabv3_resnet101_bce"),
    ("LinkNet ResNet-34", "Linknet", "resnet34", "linknet_resnet34_bce"),
    ("LinkNet ResNet-101", "Linknet", "resnet101", "linknet_resnet101_bce"),
    ("PSPNet ResNet-34", "PSPNet", "resnet34", "pspnet_resnet34_bce"),
    ("PSPNet ResNet-101", "PSPNet", "resnet101", "pspnet_resnet101_bce"),
]


def bootstrap_ci(data: np.ndarray, n_boot: int = 1000, ci: float = 0.95, seed: int = 42):
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(data, size=len(data), replace=True))) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    return float(np.percentile(means, alpha * 100)), float(np.percentile(means, (1.0 - alpha) * 100))


def run_stats(results: dict, metric_name: str, output_dir: str):
    models = list(results.keys())
    n_samples = len(results[models[0]])

    desc_rows = []
    for m in models:
        arr = results[m]
        ci_lo, ci_hi = bootstrap_ci(arr)
        sw_stat, sw_p = shapiro(arr)
        desc_rows.append({
            "Model": m,
            "Mean": float(np.mean(arr)),
            "Std": float(np.std(arr, ddof=1)),
            "Median": float(np.median(arr)),
            "CI_Lower": ci_lo,
            "CI_Upper": ci_hi,
            "Shapiro_W": float(sw_stat),
            "Shapiro_p": float(sw_p),
        })
    desc_df = pd.DataFrame(desc_rows).sort_values("Mean", ascending=False)
    desc_df.to_csv(os.path.join(output_dir, f"{metric_name.lower()}_descriptive.csv"), index=False)

    # Friedman omnibus test (kept in dedicated variables so pairwise loop cannot overwrite them)
    friedman_stat, friedman_p = friedmanchisquare(*[results[m] for m in models])

    # All pairwise Wilcoxon signed-rank tests (45 pairs for 10 models) with BH-FDR
    pair_rows = []
    raw_ps = []
    for m1, m2 in itertools.combinations(models, 2):
        w_stat, p_raw = wilcoxon(results[m1], results[m2])
        raw_ps.append(float(p_raw))
        r_eff = 1.0 - (2.0 * float(w_stat)) / (n_samples * (n_samples + 1))
        pair_rows.append({
            "Model_A": m1,
            "Model_B": m2,
            "W_stat": float(w_stat),
            "p_raw": float(p_raw),
            "Effect_r": float(r_eff),
            "Mean_Diff": float(np.mean(results[m1]) - np.mean(results[m2])),
        })

    reject, p_fdr, _, _ = multipletests(raw_ps, alpha=0.05, method="fdr_bh")
    for row, rej, pf in zip(pair_rows, reject, p_fdr):
        row["p_FDR"] = float(pf)
        row["Significant_FDR_0.05"] = bool(rej)

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(os.path.join(output_dir, f"{metric_name.lower()}_pairwise_fdr.csv"), index=False)

    print(f"\n=== {metric_name} (n={n_samples}) | Friedman chi2={friedman_stat:.4f}, p={friedman_p:.4e} ===")
    print(desc_df[["Model", "Mean", "Std", "CI_Lower", "CI_Upper"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Run 10-model statistical validation on FishEye-Seg.")
    parser.add_argument("--imgs_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--checkpoints_dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="./statistical_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = FishEyeDataset(args.imgs_dir, args.masks_dir, augment=False)
    _, _, test_idx = make_stratified_splits(ds, seed=args.seed)
    test_loader = DataLoader(Subset(ds, test_idx), batch_size=args.batch_size, shuffle=False)

    dice_results, iou_results = {}, {}
    for label, arch, enc, subdir in ALL_10_MODELS:
        ckpt_path = os.path.join(args.checkpoints_dir, subdir, "best_model.pth")
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] Missing checkpoint: {ckpt_path}")
            continue
        model = getattr(smp, arch)(
            encoder_name=enc, encoder_weights=None, in_channels=3, classes=1, activation="sigmoid"
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        model.eval()

        d_list, i_list = [], []
        with torch.no_grad():
            for imgs, masks, _ in test_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                d, i, _, _, _ = compute_metrics(model(imgs), masks, threshold=args.threshold)
                d_list.extend(d.cpu().numpy().tolist())
                i_list.extend(i.cpu().numpy().tolist())
        dice_results[label] = np.array(d_list)
        iou_results[label] = np.array(i_list)

    if len(dice_results) >= 2:
        run_stats(dice_results, "Dice", args.output_dir)
        run_stats(iou_results, "IoU", args.output_dir)
    else:
        print("Need at least 2 trained model checkpoints in --checkpoints_dir to run statistical tests.")


if __name__ == "__main__":
    main()
