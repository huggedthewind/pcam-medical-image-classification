from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from args import get_args
from dataset import PCamDataset
from model import PCamClassifier
import torch


args = get_args()
csv_dir = Path(args.csv_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

for fold in range(5):
	print(fold)

	train_set = pd.read_csv(csv_dir / f"train_fold_{fold}.csv")
	val_set = pd.read_csv(csv_dir / f"val_fold_{fold}.csv")

	# 3. Preparing datasets
	train_dataset = PCamDataset(train_set, args.raw_data_dir)
	val_dataset = PCamDataset(val_set, args.raw_data_dir)

	# 4. Create data loaders
	train_loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True)
	val_loader = DataLoader(val_dataset, batch_size=args.bs, shuffle=False)

	# 5. Initializing the model
	model = PCamClassifier(backbone=args.backbone).to(device)

	for batch in train_loader:
		inputs = batch["image"].to(device)
		targets = batch["target"].to(device)

		outputs = model(inputs)

		print("Input shape:", inputs.shape)
		print("Target shape:", targets.shape)
		print("Output shape:", outputs.shape)
		break
