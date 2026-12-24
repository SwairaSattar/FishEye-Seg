"""Photometric feature extraction and proof-of-concept Random Forest freshness screening.

Extracts 5 photometric features from segmented fish eye regions:
  1. Gray Mean
  2. Local Contrast (standard deviation of grayscale intensities inside the eye mask)
  3. CIE L* Mean
  4. CIE L* Std
  5. CIE L* Range (max - min)

Evaluates feature discrimination across Fresh (Days 1-3), Moderate (Days 4-6), and Spoiled (Days 7-11)
using Kruskal-Wallis H-tests (with eta-squared effect size), and runs binary freshness screening
(Fresh vs. Non-Fresh) with a Random Forest classifier reporting balanced accuracy, macro F1, and recall.
"""

import argparse
import os
import re
import cv2
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def extract_photometric_features(img_bgr: np.ndarray, mask_bin: np.ndarray) -> dict:
    roi = mask_bin > 0
    if roi.sum() == 0:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)[roi].astype(np.float64)
    lab_l = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0][roi].astype(np.float64)
    return {
        "Gray_Mean": float(np.mean(gray)),
        "Local_Contrast": float(np.std(gray, ddof=1)) if len(gray) > 1 else 0.0,
        "L_Mean": float(np.mean(lab_l)),
        "L_Std": float(np.std(lab_l, ddof=1)) if len(lab_l) > 1 else 0.0,
        "L_Range": float(np.max(lab_l) - np.min(lab_l)),
    }


def parse_freshness_from_filename(filename: str) -> str:
    """Map storage day (DaFiF protocol: Days 1-3 Fresh, 4-6 Moderate, 7-11 Spoiled)."""
    m = re.search(r"day[_\-\s]?(\d+)", filename.lower())
    if not m:
        return "Unknown"
    day = int(m.group(1))
    if day <= 3:
        return "Fresh"
    if day <= 6:
        return "Moderate"
    return "Spoiled"


def main():
    parser = argparse.ArgumentParser(description="Photometric feature extraction and RF freshness screening.")
    parser.add_argument("--imgs_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--output_dir", default="./freshness_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for fname in sorted(os.listdir(args.imgs_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(args.masks_dir, f"{stem}.png")
        if not os.path.exists(mask_path):
            continue
        img = cv2.imread(os.path.join(args.imgs_dir, fname))
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        feats = extract_photometric_features(img, mask)
        if feats:
            feats["Image"] = fname
            feats["Freshness_Class"] = parse_freshness_from_filename(fname)
            rows.append(feats)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.output_dir, "photometric_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"Extracted photometric features for {len(df)} images -> {out_csv}")

    labeled = df[df["Freshness_Class"].isin(["Fresh", "Moderate", "Spoiled"])].copy()
    if len(labeled) < 30:
        print("Provide Day-tagged filenames (or a labels CSV) to run Kruskal-Wallis & RF evaluation.")
        return

    feature_cols = ["Gray_Mean", "Local_Contrast", "L_Mean", "L_Std", "L_Range"]
    n = len(labeled)
    print("\n=== Kruskal-Wallis Feature Discrimination ===")
    for col in feature_cols:
        groups = [labeled[labeled["Freshness_Class"] == c][col].values for c in ("Fresh", "Moderate", "Spoiled")]
        h_stat, p_val = kruskal(*groups)
        eta_sq = max(0.0, (h_stat - 2.0) / (n - 3.0))
        print(f"{col:<16s} | H={h_stat:7.2f} | p={p_val:.4e} | eta^2={eta_sq:.3f}")

    # Binary screening: Fresh (1) vs Non-Fresh (0)
    X = labeled[feature_cols].values
    y = (labeled["Freshness_Class"] == "Fresh").astype(int).values
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = cross_val_predict(clf, X, y, cv=cv)
    print("\n=== Proof-of-Concept Binary Freshness Screening (5-Fold CV) ===")
    print(f"Balanced Accuracy : {100*balanced_accuracy_score(y, preds):.1f}%")
    print(f"Macro F1-Score    : {100*f1_score(y, preds, average='macro'):.1f}%")
    print(f"Fresh Recall      : {100*recall_score(y, preds, pos_label=1):.1f}%")
    print(f"Non-Fresh Recall  : {100*recall_score(y, preds, pos_label=0):.1f}%")


if __name__ == "__main__":
    main()
