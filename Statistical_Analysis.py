"""
Final Statistical Analysis - FishEye Segmentation

Author: [Swaira Sattar]
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION - Using your matched checkpoints
# =============================================================================

CHECKPOINT_BASE = "./checkpoints"
DATASET_IMGS = "./dataset/train/imgs"
DATASET_MASKS = "./dataset/train/masks"
OUTPUT_DIR = "./statistical_analysis/final_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use the matched checkpoint paths
MODELS = {
    'U-Net': {
        'arch': 'Unet',
        'encoder': 'resnet34',
        'checkpoint_path': './checkpoints/20260103_000500Unet+resnet34+transform/best_model.pth'
    },
    'DeepLabV3': {
        'arch': 'DeepLabV3',
        'encoder': 'resnet101',
        'checkpoint_path': './checkpoints/20260105_141144DeepLabV3+resnet101+transform/best_model.pth'
    },
    'FPN': {
        'arch': 'FPN',
        'encoder': 'resnet101',
        'checkpoint_path': './checkpoints/20251231_220240FPN+resnet101+transform/best_model.pth'
    },
    'LinkNet': {
        'arch': 'Linknet',
        'encoder': 'resnet34',
        'checkpoint_path': './checkpoints/20260104_065151Linknet+resnet34+transform/best_model.pth'
    },
    'PSPNet': {
        'arch': 'PSPNet',
        'encoder': 'resnet101',
        'checkpoint_path': './checkpoints/20260108_112129PSPNet+resnet101+transform/best_model.pth'
    }
}

# =============================================================================
# IMPORTS
# =============================================================================

print("Loading libraries...")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision import transforms
from scipy import stats
from scipy.stats import shapiro, friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Output: {OUTPUT_DIR}")

# =============================================================================
# DATASET CLASS
# =============================================================================

class FishEyeDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None, mask_transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.images = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        self.masks = sorted([f for f in os.listdir(masks_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        
        assert len(self.images) == len(self.masks), f"Mismatch: {len(self.images)} vs {len(self.masks)}"
        print(f"  Loaded {len(self.images)} samples")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        mask_path = os.path.join(self.masks_dir, self.masks[idx])
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        image = image.resize((224, 224), Image.Resampling.LANCZOS)
        mask = mask.resize((224, 224), Image.Resampling.NEAREST)
        
        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            mask = transforms.ToTensor()(mask)
            
        return image, mask, self.images[idx]

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

mask_transform = transforms.Compose([
    transforms.ToTensor()
])

# =============================================================================
# METRIC FUNCTIONS
# =============================================================================

def dice_per_image(preds, targets, eps=1e-6):
    intersection = (preds * targets).sum(dim=(2, 3))
    dice = (2. * intersection) / (preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps)
    return dice.squeeze()

def iou_per_image(preds, targets, eps=1e-6):
    intersection = (preds * targets).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) - intersection
    iou = intersection / (union + eps)
    return iou.squeeze()

# =============================================================================
# MODEL LOADING - Direct path version
# =============================================================================

def load_model(arch, encoder, checkpoint_path, device):
    """Load model from specific checkpoint path"""
    print(f"    Loading: {os.path.basename(checkpoint_path)}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    ModelClass = getattr(smp, arch)
    model = ModelClass(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation="sigmoid"
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    return model

# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_model(model, dataloader, device, threshold=0.8):
    all_dice = []
    all_iou = []
    all_names = []
    
    with torch.no_grad():
        for images, masks, names in dataloader:
            images = images.to(device)
            masks = masks.to(device).float()
            
            outputs = model(images)
            preds = (outputs > threshold).float()
            
            dice_batch = dice_per_image(preds, masks)
            iou_batch = iou_per_image(preds, masks)
            
            all_dice.extend(dice_batch.cpu().numpy().tolist())
            all_iou.extend(iou_batch.cpu().numpy().tolist())
            all_names.extend(names)
    
    return {
        'names': all_names,
        'dice': np.array(all_dice),
        'iou': np.array(all_iou)
    }

# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def bootstrap_ci(data, n_boot=1000, ci=0.95):
    rng = np.random.default_rng(42)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(data, size=len(data), replace=True)
        means.append(np.mean(sample))
    alpha = (1 - ci) / 2
    return np.percentile(means, alpha * 100), np.percentile(means, (1 - alpha) * 100)

def cohen_d(x, y):
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / pooled_std if pooled_std > 0 else 0

def run_statistical_analysis(results, metric_name='Dice'):
    models = list(results.keys())
    n_models = len(models)
    n_samples = len(results[models[0]])
    
    print(f"\n{'='*60}")
    print(f"STATISTICAL ANALYSIS: {metric_name}")
    print(f"{'='*60}")
    print(f"Models: {n_models} | Samples: {n_samples}")
    
    # Descriptive statistics
    print(f"\n--- Descriptive Statistics ---")
    desc_stats = []
    for model in models:
        data = results[model]
        mean = np.mean(data)
        std = np.std(data, ddof=1)
        median = np.median(data)
        ci_low, ci_high = bootstrap_ci(data)
        
        desc_stats.append({
            'Model': model,
            'Mean': mean,
            'Std': std,
            'Median': median,
            'Min': np.min(data),
            'Max': np.max(data),
            'CI_Lower': ci_low,
            'CI_Upper': ci_high
        })
        print(f"{model:<12s}: {mean:.4f} +/- {std:.4f} | Median: {median:.4f} | 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    
    # Normality test
    print(f"\n--- Shapiro-Wilk Normality Test ---")
    for model in models:
        stat, p = shapiro(results[model])
        status = "Normal" if p > 0.05 else "Non-normal"
        print(f"{model:<12s}: W={stat:.4f}, p={p:.4e} ({status})")
    
    # Friedman test
    print(f"\n--- Friedman Test (Omnibus) ---")
    friedman_data = [results[m] for m in models]
    stat, p = friedmanchisquare(*friedman_data)
    print(f"Chi-square = {stat:.4f}, p = {p:.4e}")
    print(f"Result: {'Significant differences' if p < 0.05 else 'No significant differences'} among models")
    
    # Pairwise tests
    baseline = max(results, key=lambda x: np.mean(results[x]))
    print(f"\n--- Pairwise Wilcoxon Tests (vs {baseline}) ---")
    
    pairwise = []
    p_values = []
    
    for model in models:
        if model == baseline:
            continue
        
        stat, p = wilcoxon(results[baseline], results[model])
        p_values.append(p)
        
        effect_r = 1 - (2 * stat) / (n_samples * (n_samples + 1))
        effect_d = cohen_d(results[baseline], results[model])
        mean_diff = np.mean(results[baseline]) - np.mean(results[model])
        
        pairwise.append({
            'Comparison': f"{baseline} vs {model}",
            'W_stat': stat,
            'p_raw': p,
            'Effect_r': effect_r,
            'Effect_d': effect_d,
            'Mean_Diff': mean_diff
        })
    
    # FDR correction
    reject, p_corr, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')
    
    print(f"\n--- Benjamini-Hochberg FDR Correction ---")
    print(f"{'Comparison':<20} {'p-raw':<10} {'p-FDR':<10} {'Signif':<8} {'Effect r':<10}")
    print("-" * 70)
    
    for i, comp in enumerate(pairwise):
        comp['p_fdr'] = p_corr[i]
        comp['significant'] = reject[i]
        
        stars = "***" if reject[i] and p_corr[i] < 0.001 else \
                "**" if reject[i] and p_corr[i] < 0.01 else \
                "*" if reject[i] else "ns"
        
        print(f"{comp['Comparison']:<20} {comp['p_raw']:<10.4f} {p_corr[i]:<10.4f} {stars:<8} {comp['Effect_r']:>10.3f}")
    
    return {
        'descriptive': pd.DataFrame(desc_stats),
        'pairwise': pd.DataFrame(pairwise),
        'friedman': {'stat': stat, 'p': p},
        'baseline': baseline
    }

# =============================================================================
# PLOTS
# =============================================================================

def create_boxplot(results, output_dir, metric_name):
    models = list(results.keys())
    data_list = [results[m] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data_list, labels=models, patch_artist=True, notch=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='red', markersize=8))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel(f'{metric_name} Score', fontweight='bold')
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_title(f'{metric_name} Score Distribution (n={len(data_list[0])})', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{metric_name.lower()}_boxplot.png'), dpi=300)
    plt.close()
    print(f"  Saved: {metric_name.lower()}_boxplot.png")

def create_violin_plot(results, output_dir, metric_name):
    fig, ax = plt.subplots(figsize=(10, 6))
    df = pd.DataFrame(results)
    df_melted = df.melt(var_name='Model', value_name=metric_name)
    sns.violinplot(data=df_melted, x='Model', y=metric_name, palette='Set3', ax=ax)
    ax.set_ylim([0, 1])
    ax.set_title(f'{metric_name} Probability Density', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{metric_name.lower()}_violin.png'), dpi=300)
    plt.close()
    print(f"  Saved: {metric_name.lower()}_violin.png")

def create_correlation_heatmap(results, output_dir, metric_name):
    fig, ax = plt.subplots(figsize=(8, 7))
    df = pd.DataFrame(results)
    corr = df.corr(method='spearman')
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.3f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title(f'Spearman Correlation - {metric_name} Scores\nBetween Model Predictions', 
                 fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{metric_name.lower()}_correlation.png'), dpi=300)
    plt.close()
    print(f"  Saved: {metric_name.lower()}_correlation.png")

def create_mean_comparison_plot(stats_results, output_dir, metric_name):
    fig, ax = plt.subplots(figsize=(10, 6))
    desc = stats_results['descriptive']
    models = desc['Model']
    means = desc['Mean']
    ci_lower = desc['CI_Lower']
    ci_upper = desc['CI_Upper']
    
    lower_err = means - ci_lower
    upper_err = ci_upper - means
    asymmetric_err = [lower_err, upper_err]
    
    x_pos = np.arange(len(models))
    bars = ax.bar(x_pos, means, yerr=asymmetric_err, capsize=5,
                  color=plt.cm.Set3(np.linspace(0, 1, len(models))),
                  edgecolor='black', linewidth=1.2, alpha=0.8)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.set_ylabel(f'Mean {metric_name} Score', fontweight='bold')
    ax.set_xlabel('Model', fontweight='bold')
    ax.set_title(f'Mean {metric_name} Scores with 95% Bootstrap Confidence Intervals',
                 fontweight='bold', pad=20)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{mean:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{metric_name.lower()}_mean_comparison.png'), dpi=300)
    plt.close()
    print(f"  Saved: {metric_name.lower()}_mean_comparison.png")

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*70)
    print("FISH EYE SEGMENTATION - FINAL STATISTICAL ANALYSIS")
    print("Using matched checkpoints from original results")
    print("="*70)
    
    # Load dataset
    print("\n[1/4] Loading dataset...")
    dataset = FishEyeDataset(DATASET_IMGS, DATASET_MASKS, val_transform, mask_transform)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_dataset = random_split(dataset, [train_size, val_size], 
                                  generator=torch.Generator().manual_seed(42))
    
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    print(f"Validation samples: {len(val_dataset)}")
    
    # Evaluate all models
    print("\n[2/4] Evaluating models...")
    all_results = {'Dice': {}, 'IoU': {}}
    
    for name, config in MODELS.items():
        print(f"\n  {name}:")
        try:
            model = load_model(config['arch'], config['encoder'], 
                             config['checkpoint_path'], DEVICE)
            
            metrics = evaluate_model(model, val_loader, DEVICE)
            all_results['Dice'][name] = metrics['dice']
            all_results['IoU'][name] = metrics['iou']
            
            df = pd.DataFrame({
                'Image': metrics['names'],
                'Dice': metrics['dice'],
                'IoU': metrics['iou']
            })
            df.to_csv(os.path.join(OUTPUT_DIR, f'{name}_per_image.csv'), index=False)
            
            print(f"    Mean Dice: {np.mean(metrics['dice']):.4f}")
            print(f"    Mean IoU:  {np.mean(metrics['iou']):.4f}")
            
        except Exception as e:
            print(f"    ERROR: {e}")
            continue
    
    if len(all_results['Dice']) < 2:
        print("ERROR: Need at least 2 models")
        return
    
    # Statistical analysis
    print("\n[3/4] Running statistical tests...")
    dice_stats = run_statistical_analysis(all_results['Dice'], 'Dice')
    iou_stats = run_statistical_analysis(all_results['IoU'], 'IoU')
    
    # Create all visualizations
    print("\n[4/4] Creating visualizations...")
    create_boxplot(all_results['Dice'], OUTPUT_DIR, 'Dice')
    create_violin_plot(all_results['Dice'], OUTPUT_DIR, 'Dice')
    create_correlation_heatmap(all_results['Dice'], OUTPUT_DIR, 'Dice')
    create_mean_comparison_plot(dice_stats, OUTPUT_DIR, 'Dice')
    
    create_boxplot(all_results['IoU'], OUTPUT_DIR, 'IoU')
    create_violin_plot(all_results['IoU'], OUTPUT_DIR, 'IoU')
    create_correlation_heatmap(all_results['IoU'], OUTPUT_DIR, 'IoU')
    create_mean_comparison_plot(iou_stats, OUTPUT_DIR, 'IoU')
    
    # Save CSV files
    print("\nSaving CSV files...")
    dice_stats['descriptive'].to_csv(os.path.join(OUTPUT_DIR, 'dice_descriptive.csv'), index=False)
    dice_stats['pairwise'].to_csv(os.path.join(OUTPUT_DIR, 'dice_pairwise.csv'), index=False)
    iou_stats['descriptive'].to_csv(os.path.join(OUTPUT_DIR, 'iou_descriptive.csv'), index=False)
    iou_stats['pairwise'].to_csv(os.path.join(OUTPUT_DIR, 'iou_pairwise.csv'), index=False)
    
    # Summary report
    with open(os.path.join(OUTPUT_DIR, 'SUMMARY_REPORT.txt'), 'w') as f:
        f.write("FISH EYE SEGMENTATION - STATISTICAL ANALYSIS REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Generated: {pd.Timestamp.now()}\n")
        f.write(f"Validation images: {len(val_dataset)}\n\n")
        
        f.write("DICE COEFFICIENT RESULTS\n")
        f.write("-"*40 + "\n")
        f.write(dice_stats['descriptive'].to_string(index=False))
        f.write(f"\n\nFriedman test: Chi-square={dice_stats['friedman']['stat']:.4f}, p={dice_stats['friedman']['p']:.4e}\n")
        f.write(f"Baseline model: {dice_stats['baseline']}\n\n")
        
        f.write("PAIRWISE COMPARISONS (Wilcoxon signed-rank with FDR)\n")
        f.write("-"*40 + "\n")
        f.write(dice_stats['pairwise'].to_string(index=False))
        f.write("\n\nSignificance: * p<0.05, ** p<0.01, *** p<0.001\n")
        f.write("Effect size r: 0.1=small, 0.3=medium, 0.5=large\n")
    
    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"{'='*70}")
    
    # List all output files
    print("\nOutput files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")
    
    # Summary table for paper
    print("\nSUMMARY TABLE (copy to paper):")
    print(f"{'Model':<12} {'Dice':<25} {'IoU':<25}")
    print("-" * 65)
    for _, row in dice_stats['descriptive'].iterrows():
        model = row['Model']
        dice_str = f"{row['Mean']:.4f} [{row['CI_Lower']:.4f}, {row['CI_Upper']:.4f}]"
        
        iou_row = iou_stats['descriptive'][iou_stats['descriptive']['Model'] == model].iloc[0]
        iou_str = f"{iou_row['Mean']:.4f} [{iou_row['CI_Lower']:.4f}, {iou_row['CI_Upper']:.4f}]"
        
        print(f"{model:<12} {dice_str:<25} {iou_str:<25}")

if __name__ == "__main__":
    main()