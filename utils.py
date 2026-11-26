import matplotlib.pyplot as plt
from pathlib import Path


def plot_metric(train_values, val_values, metric_name, fold, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_values) + 1)
    ax.plot(epochs, train_values, label="Training")
    ax.plot(epochs, val_values, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"{metric_name}")
    ax.set_title(f"Fold {fold + 1} - Training and Validation {metric_name}")
    ax.legend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / f"fold_{fold}_{metric_name.lower()}_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
