from pathlib import Path
import pandas as pd

from dataset import PCamDataset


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