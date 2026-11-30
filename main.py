from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from args import get_args
from dataset import PCamDataset
from model import PCamClassifier
from trainer import train_model
import torch
from torchvision import transforms


args = get_args()
csv_dir = Path(args.csv_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

imagenet_normalization = transforms.Normalize(
	mean=[0.485, 0.456, 0.406],
	std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
	transforms.ToTensor(),
	transforms.RandomHorizontalFlip(p=0.5),
	transforms.RandomVerticalFlip(p=0.5),
	imagenet_normalization
])

validation_transform = transforms.Compose([
	transforms.ToTensor(),
	imagenet_normalization
])

folds_to_run = range(5) if args.fold is None else [args.fold]

for fold in folds_to_run:
	print(fold)

	train_set = pd.read_csv(csv_dir / f"train_fold_{fold}.csv")
	val_set = pd.read_csv(csv_dir / f"val_fold_{fold}.csv")

	# 3. Preparing datasets
	train_dataset = PCamDataset(train_set, args.raw_data_dir, transform=train_transform)
	val_dataset = PCamDataset(val_set, args.raw_data_dir, transform=validation_transform)

	# 4. Create data loaders
	train_loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True)
	val_loader = DataLoader(val_dataset, batch_size=args.bs, shuffle=False)

	# 5. Initializing the model
	model = PCamClassifier(backbone=args.backbone).to(device)

	# 6. Train the model
	train_model(model, train_loader, val_loader, fold, device, args)
