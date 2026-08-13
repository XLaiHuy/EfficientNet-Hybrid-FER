"""
Facial Emotion Recognition (FER) - Unified Evaluation Script
Evaluates a trained checkpoint on FER-2013 or CK+ test benchmarks.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models import EmotionHybridLSTMModel, EmotionCNNBaselineModel
from datasets import get_fer2013_loaders, get_ckplus_loaders, FER2013_EMOTIONS
from utils import compute_metrics, plot_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Facial Emotion Recognition Model Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained .pth model checkpoint")
    parser.add_argument("--model", type=str, default="hybrid_lstm", choices=["hybrid_lstm", "cnn_baseline"],
                        help="Model architecture type")
    parser.add_argument("--dataset", type=str, default="fer2013", choices=["fer2013", "ckplus"],
                        help="Benchmark dataset to evaluate on")
    parser.add_argument("--data_dir", type=str, default="data/CK+48",
                        help="Path to CK+ dataset directory")
    parser.add_argument("--test_dir", type=str, default="data/fer2013/test",
                        help="Path to FER-2013 test directory")
    parser.add_argument("--train_dir", type=str, default="data/fer2013/train",
                        help="Path to FER-2013 train directory (placeholder for loader)")
    parser.add_argument("--num_classes", type=int, default=7,
                        help="Number of classes")
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="Hidden dimension for Custom LSTM cell")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Evaluation batch size")
    parser.add_argument("--img_size", type=int, default=112,
                        help="Image resolution")
    parser.add_argument("--save_dir", type=str, default="evaluation_results",
                        help="Directory to save evaluation reports and plots")
    return parser.parse_args()


def evaluate():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("⚖️ BENCHMARK EVALUATION FOR FACIAL EMOTION RECOGNITION")
    print(f"  • Model Checkpoint : {args.checkpoint}")
    print(f"  • Model Type       : {args.model.upper()}")
    print(f"  • Test Dataset     : {args.dataset.upper()}")
    print(f"  • Evaluation Device: {device}")
    print("=" * 70)

    # 1. Load Test DataLoader
    if args.dataset == "fer2013":
        _, test_loader = get_fer2013_loaders(
            args.train_dir, args.test_dir, batch_size=args.batch_size, img_size=(args.img_size, args.img_size)
        )
    else:
        _, test_loader = get_ckplus_loaders(
            args.data_dir, batch_size=args.batch_size, img_size=(args.img_size, args.img_size)
        )

    # 2. Instantiate Model
    if args.model == "hybrid_lstm":
        model = EmotionHybridLSTMModel(num_classes=args.num_classes, hidden_dim=args.hidden_dim, pretrained=False)
    else:
        model = EmotionCNNBaselineModel(num_classes=args.num_classes, pretrained=False)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")

    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    # 3. Inference Loop
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Evaluating", leave=True):
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # 4. Compute Metrics
    class_names = list(FER2013_EMOTIONS.values())
    metrics = compute_metrics(all_labels, all_preds, target_names=class_names)

    print("\n" + "=" * 50)
    print(f"🎯 ACCURACY: {metrics['accuracy'] * 100:.2f}%")
    print(f"🎯 MACRO F1: {metrics['f1_macro']:.4f}")
    print(f"🎯 WEIGHTED F1: {metrics['f1_weighted']:.4f}")
    print("=" * 50)
    print("\n📊 CLASSIFICATION REPORT:")
    print(metrics["report"])

    # 5. Save Artifacts
    cm_plot_path = save_path / f"eval_cm_{args.model}_{args.dataset}.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        save_path=cm_plot_path,
        title=f"Evaluation Confusion Matrix: {args.model.upper()} ({metrics['accuracy']*100:.1f}%)"
    )

    out_metrics_file = save_path / f"eval_metrics_{args.model}_{args.dataset}.json"
    with open(out_metrics_file, "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "model": args.model,
            "dataset": args.dataset,
            "accuracy": round(metrics["accuracy"], 4),
            "f1_macro": round(metrics["f1_macro"], 4),
            "f1_weighted": round(metrics["f1_weighted"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4)
        }, f, indent=2)

    print(f"\n[DONE] Evaluation plots and report saved to {save_path}/")


if __name__ == "__main__":
    evaluate()
