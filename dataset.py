from torch.utils.data import Dataset
from pathlib import Path
import h5py
from torchvision import transforms
import torch


class PCamDataset(Dataset):
	def __init__(self, manifest, raw_data_dir, transform=None):
		self.raw_data_dir = Path(raw_data_dir)
		self.manifest = manifest
		self.transform = transform if transform is not None else transforms.ToTensor()

	def __len__(self):
		return len(self.manifest)

	def __getitem__(self, idx):
		sample = self.manifest.iloc[idx]
		source_split = sample["source_split"]
		sample_index = sample["sample_index"]
		label = sample["label"]

		img_filename = f"camelyonpatch_level_2_split_{source_split}_x.h5"
		img_path = self.raw_data_dir / img_filename

		with h5py.File(img_path, "r") as file:
			image = file["x"][sample_index]
			image = self.transform(image)

		target = torch.tensor(int(label), dtype=torch.long)

		res = {
			'image': image,
			'target': target
		}

		return res