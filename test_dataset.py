from pathlib import Path
import pandas as pd

from dataset import PCamDataset
from torch.utils.data import DataLoader


manifest_path = Path("data/csvs/train_fold_0.csv")
raw_data_dir = Path("data/raw")

manifest = pd.read_csv(manifest_path)
dataset = PCamDataset(manifest, raw_data_dir)

sample = dataset[0]

print("Dataset length:", len(dataset))
print("Sample keys:", sample.keys())
print("Image shape:", sample["image"].shape)
print("Image dtype:", sample["image"].dtype)
print("Image minimum:", sample["image"].min().item())
print("Image maximum:", sample["image"].max().item())
print("Target shape:", sample["target"].shape)
print("Target dtype:", sample["target"].dtype)
print("Target value:", sample["target"].item())

verification_loader = DataLoader(dataset, batch_size=16, shuffle=False)

for batch in verification_loader:
    print("Batch image shape:", batch["image"].shape)
    print("Batch image dtype:", batch["image"].dtype)
    print("Batch target shape:", batch["target"].shape)
    print("Batch target dtype:", batch["target"].dtype)
    break
