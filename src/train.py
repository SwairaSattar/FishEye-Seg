"""Unified training, evaluation, and loss/threshold ablation script for FishEye-Seg.

Supports all 10 benchmark configurations:
  Architectures: Unet, DeepLabV3, PSPNet, FPN, Linknet
  Encoders:      resnet34, resnet101
  Losses:        bce, dice, bce_dice
"""

import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
from sklearn.model_selection import train_test_split
import segmentation_models_pytorch as smp


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_strata(filename: str) -> str:
    """Infer stratification key from DaFiF filename (species + storage day if present)."""
    stem = os.path.splitext(filename)[0].lower()
    species = "other"
    for sp in ("mackerel", "tilapia", "tuna"):
        if sp in stem:
            species = sp
            break
    return species


class FishEyeDataset(Dataset):
    def __init__(self, imgs_dir: str, masks_dir: str, augment: bool = False):
        self.imgs_dir = imgs_dir
        self.masks_dir = masks_dir
        self.augment = augment
        self.images = sorted(
            f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        self.masks = sorted(
            f for f in os.listdir(masks_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        assert len(self.images) == len(self.masks), (
            f"Image/mask count mismatch: {len(self.images)} vs {len(self.masks)}"
        )
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        self.color_jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.imgs_dir, self.images[idx])).convert("RGB")
        mask = Image.open(os.path.join(self.masks_dir, self.masks[idx])).convert("L")

        img = img.resize((224, 224), Image.Resampling.LANCZOS)
        mask = mask.resize((224, 224), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            angle = random.uniform(-15.0, 15.0)
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
            img = self.color_jitter(img)

        img_t = self.normalize(TF.to_tensor(img))
        mask_t = (TF.to_tensor(mask) > 0.5).float()
        return img_t, mask_t, self.images[idx]


class SoftDiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, probs, targets):
        inter = (probs * targets).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


def get_loss_fn(name: str):
    bce = nn.BCELoss()
    dice = SoftDiceLoss()
    if name == "bce":
        return bce
    if name == "dice":
        return dice
    if name == "bce_dice":
        return lambda p, t: 0.5 * bce(p, t) + 0.5 * dice(p, t)
    raise ValueError(f"Unsupported loss: {name}")


def compute_metrics(probs, targets, threshold: float = 0.80, eps: float = 1e-6):
    preds = (probs > threshold).float()
    inter = (preds * targets).sum(dim=(2, 3))
    pred_sum = preds.sum(dim=(2, 3))
    targ_sum = targets.sum(dim=(2, 3))
    dice = (2.0 * inter) / (pred_sum + targ_sum + eps)
    iou = inter / (pred_sum + targ_sum - inter + eps)
    tp = inter
    fp = (preds * (1.0 - targets)).sum(dim=(2, 3))
    tn = ((1.0 - preds) * (1.0 - targets)).sum(dim=(2, 3))
    precision = tp / (tp + fp + eps)
    fpr = fp / (fp + tn + eps)
    brier = ((probs - targets) ** 2).mean(dim=(2, 3))
    return dice.squeeze(1), iou.squeeze(1), precision.squeeze(1), fpr.squeeze(1), brier.squeeze(1)


def make_stratified_splits(dataset: FishEyeDataset, seed: int = 42):
    """80% train / 10% val / 10% test image-level stratified split."""
    indices = np.arange(len(dataset))
    strata = [infer_strata(f) for f in dataset.images]
    train_idx, temp_idx, _, temp_strata = train_test_split(
        indices, strata, test_size=0.20, random_state=seed, stratify=strata
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=temp_strata
    )
    return train_idx, val_idx, test_idx


def main():
    parser = argparse.ArgumentParser(description="Train FishEye-Seg segmentation model.")
    parser.add_argument("--arch", default="Unet", choices=["Unet", "DeepLabV3", "PSPNet", "FPN", "Linknet"])
    parser.add_argument("--encoder", default="resnet34", choices=["resnet34", "resnet101"])
    parser.add_argument("--loss", default="bce", choices=["bce", "dice", "bce_dice"])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgs_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--output_dir", default="./checkpoints/unet_resnet34_bce")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_train_ds = FishEyeDataset(args.imgs_dir, args.masks_dir, augment=True)
    full_eval_ds = FishEyeDataset(args.imgs_dir, args.masks_dir, augment=False)
    train_idx, val_idx, test_idx = make_stratified_splits(full_eval_ds, seed=args.seed)

    train_loader = DataLoader(Subset(full_train_ds, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_eval_ds, val_idx), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(Subset(full_eval_ds, test_idx), batch_size=args.batch_size, shuffle=False)

    model_cls = getattr(smp, args.arch)
    model = model_cls(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation="sigmoid",
    ).to(device)

    criterion = get_loss_fn(args.loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_dice = -1.0
    best_path = os.path.join(args.output_dir, "best_model.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            probs = model(imgs)
            loss = criterion(probs, masks)
            loss.backward()
            optimizer.step()

        model.eval()
        val_dices = []
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                probs = model(imgs)
                dice, _, _, _, _ = compute_metrics(probs, masks, threshold=args.threshold)
                val_dices.extend(dice.cpu().numpy().tolist())

        mean_val_dice = float(np.mean(val_dices))
        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "loss": args.loss,
                    "val_dice": best_val_dice,
                    "model_state_dict": model.state_dict(),
                },
                best_path,
            )
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{args.epochs}] Val Dice ({args.threshold}): {mean_val_dice:.4f} (Best: {best_val_dice:.4f})")

    # Final evaluation on held-out test set at both tau=0.50 and tau=0.80
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for tau in (0.50, 0.80):
        d_all, i_all, p_all, f_all, b_all = [], [], [], [], []
        with torch.no_grad():
            for imgs, masks, _ in test_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                probs = model(imgs)
                d, i, p, f, b = compute_metrics(probs, masks, threshold=tau)
                d_all.extend(d.cpu().numpy().tolist())
                i_all.extend(i.cpu().numpy().tolist())
                p_all.extend(p.cpu().numpy().tolist())
                f_all.extend(f.cpu().numpy().tolist())
                b_all.extend(b.cpu().numpy().tolist())
        print(
            f"Test (n={len(d_all)}, tau={tau:.2f}) | "
            f"Dice={np.mean(d_all):.4f}±{np.std(d_all, ddof=1):.4f} | "
            f"IoU={np.mean(i_all):.4f}±{np.std(i_all, ddof=1):.4f} | "
            f"Prec={100*np.mean(p_all):.2f}% | FPR={100*np.mean(f_all):.2f}% | Brier={np.mean(b_all):.4f}"
        )


if __name__ == "__main__":
    main()
