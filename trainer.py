import torch.optim as optim
import torch.nn as nn
import torch
from pathlib import Path
from utils import plot_metric
from tqdm import tqdm


def train_model(model, train_loader, val_loader, fold, device, args):
	criterion = nn.CrossEntropyLoss()
	optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
	train_losses = []
	validation_losses = []
	training_accuracies = []
	validation_accuracies = []
	best_val_loss = float("inf")
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	checkpoint_path = output_dir / f"best_model_fold_{fold}.pth"

	for epoch in range(args.epochs):
		model.train()
		running_loss = 0
		correct_predictions = 0
		total_samples = 0

		for batch in tqdm(train_loader, desc=f"Fold {fold + 1} | Epoch {epoch + 1}/{args.epochs} | Training", leave=False):
			inputs = batch['image'].to(device)
			labels = batch['target'].to(device)
			optimizer.zero_grad()
			outputs = model(inputs)
			predictions = torch.argmax(outputs, dim=1)
			correct_predictions += (predictions == labels).sum().item()
			total_samples += len(labels)
			loss = criterion(outputs, labels)
			loss.backward()
			optimizer.step()
			running_loss += loss.item()

		train_loss = running_loss / len(train_loader)
		train_losses.append(train_loss)
		val_loss, val_accuracy = validate_model(model, val_loader, criterion, device)
		if val_loss < best_val_loss:
			best_val_loss = val_loss
			torch.save(model.state_dict(), checkpoint_path)
			print(f"Saved best model: {checkpoint_path}")
		validation_losses.append(val_loss)
		validation_accuracies.append(val_accuracy)
		train_accuracy = correct_predictions / total_samples
		training_accuracies.append(train_accuracy)

		print(f'Current fold: {fold + 1}.\n'
		      f'Current epoch: {epoch + 1}/{args.epochs}.\n'
			  f'Train loss: {train_loss}.\n'
			  f'Validation loss: {val_loss}.\n'
			  f'Train accuracy: {train_accuracy}.\n'
			  f'Validation accuracy: {val_accuracy}.')

	plot_metric(train_losses, validation_losses, "Loss", fold, output_dir)
	plot_metric(training_accuracies, validation_accuracies, "Accuracy", fold, output_dir)


def validate_model(model, val_loader, criterion, device):
	model.eval()
	running_loss = 0
	correct_predictions = 0
	total_samples = 0

	with torch.no_grad():
		for batch in tqdm(val_loader, desc="Validation", leave=False):
			inputs = batch['image'].to(device)
			labels = batch['target'].to(device)

			outputs = model(inputs)
			predictions = torch.argmax(outputs, dim=1)
			correct_predictions += (predictions == labels).sum().item()
			total_samples += len(labels)
			loss = criterion(outputs, labels)
			running_loss += loss.item()

	val_loss = running_loss / len(val_loader)
	val_accuracy = correct_predictions / total_samples

	return val_loss, val_accuracy
