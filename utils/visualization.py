from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_training_history(history: dict, save_path: str | Path | None = None):
    plt.figure(figsize=(14, 5))
    
    # Accuracy curve
    plt.subplot(1, 2, 1)
    if "train_acc" in history and history["train_acc"]:
        plt.plot(history["train_acc"], label="Train Accuracy", color="#1f77b4", lw=2)
    if "val_acc" in history and history["val_acc"]:
        plt.plot(history["val_acc"], label="Validation Accuracy", color="#ff7f0e", lw=2, linestyle="--")
    plt.title("Model Accuracy History", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":", alpha=0.6)

    # Loss curve
    plt.subplot(1, 2, 2)
    if "train_loss" in history and history["train_loss"]:
        plt.plot(history["train_loss"], label="Train Loss", color="#2ca02c", lw=2)
    if "val_loss" in history and history["val_loss"]:
        plt.plot(history["val_loss"], label="Validation Loss", color="#d62728", lw=2, linestyle="--")
    plt.title("Model Loss History", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: str | Path | None = None, title: str = "Confusion Matrix"):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True
    )
    plt.title(title, fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Emotion", fontsize=12)
    plt.ylabel("Ground Truth Emotion", fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=300, bbox_inches="tight")
    plt.close()
