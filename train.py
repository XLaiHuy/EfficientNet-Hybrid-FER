"""
Facial Emotion Recognition (FER) - Unified Training Script
Supports Architectures:
1. EfficientNet-B0 + Custom 4-Gate LSTM Head (Proposed SOTA Hybrid Model)
2. EfficientNet-B0 + Multi-Stage CNN/Dense Head (Baseline Architecture)

Supports Datasets:
1. FER-2013 (In-the-wild facial expressions with two-stage training)
2. CK+ (Cohn-Kanade+ laboratory facial expression transfer learning)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models import EmotionHybridLSTMModel, EmotionCNNBaselineModel
from datasets import get_fer2013_loaders, get_ckplus_loaders, FER2013_EMOTIONS
from utils import EarlyStopping, compute_metrics, plot_training_history, plot_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Train Facial Emotion Recognition Models")
    parser.add_argument("--model", type=str, default="hybrid_lstm", choices=["hybrid_lstm", "cnn_baseline"],
                        help="Model architecture to train")
    parser.add_argument("--dataset", type=str, default="fer2013", choices=["fer2013", "ckplus"],
                        help="Target benchmark dataset")
    parser.add_argument("--data_dir", type=str, default="data/CK+48",
                        help="Path to CK+ root dataset directory")
    parser.add_argument("--train_dir", type=str, default="data/fer2013/train",
                        help="Path to FER-2013 train directory")
    parser.add_argument("--test_dir", type=str, default="data/fer2013/test",
                        help="Path to FER-2013 test directory")
    parser.add_argument("--num_classes", type=int, default=7,
                        help="Number of emotion categories")
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="Hidden dimension for Custom LSTM cell")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-2,
                        help="Weight decay for AdamW optimizer")
    parser.add_argument("--epochs_phase1", type=int, default=10,
                        help="Warmup epochs (Backbone frozen)")
    parser.add_argument("--epochs_phase2", type=int, default=35,
                        help="Fine-tune epochs (Full network unfrozen)")
    parser.add_argument("--img_size", type=int, default=112,
                        help="Input image resolution (H=W)")
    parser.add_argument("--pretrained_pth", type=str, default=None,
                        help="Path to pretrained weights to initialize from")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints and evaluation artifacts")
    parser.add_argument("--patience", type=int, default=8,
                        help="Early stopping patience in Phase 2")
    return parser.parse_args()


def train():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"🚀 TRAINING FACIAL EMOTION RECOGNITION SYSTEM")
    print(f"  • Architecture : {args.model.upper()}")
    print(f"  • Dataset      : {args.dataset.upper()}")
    print(f"  • Device       : {device}")
    print("=" * 70)

    # 1. Initialize DataLoaders
    print("\n[1/4] Loading Dataset...")
    if args.dataset == "fer2013":
        train_loader, val_loader = get_fer2013_loaders(
            args.train_dir, args.test_dir, batch_size=args.batch_size, img_size=(args.img_size, args.img_size)
        )
    else:
        train_loader, val_loader = get_ckplus_loaders(
            args.data_dir, batch_size=args.batch_size, img_size=(args.img_size, args.img_size)
        )

    # 2. Build Model Architecture
    print(f"\n[2/4] Initializing Model Architecture: {args.model}...")
    if args.model == "hybrid_lstm":
        model = EmotionHybridLSTMModel(num_classes=args.num_classes, hidden_dim=args.hidden_dim, pretrained=True)
    else:
        model = EmotionCNNBaselineModel(num_classes=args.num_classes, pretrained=True)

    if args.pretrained_pth and os.path.exists(args.pretrained_pth):
        print(f"  -> Loading Pretrained Checkpoint: {args.pretrained_pth}")
        model.load_state_dict(torch.load(args.pretrained_pth, map_location=device), strict=False)

    model = model.to(device)

    # 3. Setup Loss, Optimizer, Scheduler & Scaler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    use_cuda = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda') if use_cuda else None
    early_stopper = EarlyStopping(patience=args.patience)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_val_acc = 0.0
    best_model_path = save_path / f"best_{args.model}_{args.dataset}.pth"

    def run_epoch(is_train: bool):
        model.train() if is_train else model.eval()
        running_loss = 0.0
        all_preds, all_labels = [], []

        with torch.set_grad_enabled(is_train):
            for imgs, labels in tqdm(train_loader if is_train else val_loader, leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                if is_train:
                    optimizer.zero_grad()

                if use_cuda:
                    with torch.amp.autocast('cuda'):
                        outputs = model(imgs)
                        loss = criterion(outputs, labels)
                    if is_train:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    if is_train:
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * labels.size(0)
                all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        total_samples = len(all_labels)
        epoch_loss = running_loss / total_samples if total_samples > 0 else 0
        epoch_acc = (np.array(all_preds) == np.array(all_labels)).mean()
        return epoch_loss, epoch_acc, all_labels, all_preds

    # 4. Two-Stage Training Schedule
    print("\n[3/4] Starting Optimization Pipeline...")
    phases = ["Phase 1: Warmup (Backbone Frozen)", "Phase 2: Fine-Tuning (Full Network Unfrozen)"]

    for phase_idx, phase_name in enumerate(phases):
        print(f"\n{'='*30} {phase_name} {'='*30}")
        if phase_idx == 0:
            for param in model.backbone.parameters():
                param.requires_grad = False
            epochs = args.epochs_phase1
        else:
            for param in model.parameters():
                param.requires_grad = True
            epochs = args.epochs_phase2

        for ep in range(1, epochs + 1):
            t0 = time.time()
            t_loss, t_acc, _, _ = run_epoch(is_train=True)
            v_loss, v_acc, v_labels, v_preds = run_epoch(is_train=False)
            elapsed = time.time() - t0

            history["train_acc"].append(float(t_acc))
            history["val_acc"].append(float(v_acc))
            history["train_loss"].append(float(t_loss))
            history["val_loss"].append(float(v_loss))

            curr_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{ep:2d}/{epochs:2d}] | Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} | LR: {curr_lr:.6f} | ({elapsed:.1f}s)")

            if phase_idx == 1:
                scheduler.step(v_acc)
                if early_stopper(v_acc):
                    print(f"🛑 Early stopping triggered after {ep} epochs without validation accuracy improvement.")
                    break

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                torch.save(model.state_dict(), str(best_model_path))
                print(f"  ⭐ New Best Validation Accuracy: {best_val_acc:.4f} -> Checkpoint Saved to {best_model_path}")

    # 5. Final Evaluation and Artifact Saving
    print("\n[4/4] Generating Evaluation Report and Visualization Artifacts...")
    plot_training_history(history, save_path=save_path / f"training_curves_{args.model}_{args.dataset}.png")

    class_names = list(FER2013_EMOTIONS.values())
    metrics = compute_metrics(v_labels, v_preds, target_names=class_names)
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        save_path=save_path / f"confusion_matrix_{args.model}_{args.dataset}.png",
        title=f"{args.model.upper()} on {args.dataset.upper()} (Best Acc: {best_val_acc:.4f})"
    )

    print("\n📊 CLASSIFICATION REPORT:")
    print(metrics["report"])

    report_data = {
        "model": args.model,
        "dataset": args.dataset,
        "best_val_accuracy": round(float(best_val_acc), 4),
        "f1_macro": round(metrics["f1_macro"], 4),
        "f1_weighted": round(metrics["f1_weighted"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "epochs_trained": len(history["train_acc"])
    }
    with open(save_path / f"metrics_{args.model}_{args.dataset}.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\n[DONE] Training complete! Best accuracy: {best_val_acc:.4f}. Model saved to {best_model_path}")


if __name__ == "__main__":
    train()
