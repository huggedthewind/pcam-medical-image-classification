import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


raw_data_dir = Path("data/raw")
csv_dir = Path("data/csvs")


train_metadata_path = (raw_data_dir / "camelyonpatch_level_2_split_train_meta.csv")
train_metadata = pd.read_csv(train_metadata_path, index_col=0)

train_metadata["source_split"] = "train"
train_metadata["sample_index"] = train_metadata.index

valid_metadata_path = (raw_data_dir / "camelyonpatch_level_2_split_valid_meta.csv")
valid_metadata = pd.read_csv(valid_metadata_path, index_col=0)

valid_metadata["source_split"] = "valid"
valid_metadata["sample_index"] = valid_metadata.index

development_metadata = pd.concat([train_metadata, valid_metadata], ignore_index=True)
development_metadata["label"] = (development_metadata["center_tumor_patch"].astype(int))

sgkf = StratifiedGroupKFold(
	n_splits=5,
	shuffle=True,
	random_state=42
)

splits = sgkf.split(development_metadata.index, development_metadata["label"], development_metadata["wsi"])

for fold, (train_indices, val_indices) in enumerate(splits):
	display_fold = fold + 1

	train_df = development_metadata.iloc[train_indices]
	train_df.to_csv(
		os.path.join(csv_dir, f"train_fold_{fold}.csv"),
		index=False
	)

	val_df = development_metadata.iloc[val_indices]
	val_df.to_csv(
		os.path.join(csv_dir, f"val_fold_{fold}.csv"),
		index=False
	)

	train_class_counts = train_df["label"].value_counts().sort_index()
	val_class_counts = val_df["label"].value_counts().sort_index()
	
	print(f"Fold {display_fold}")
	
	print(train_class_counts)
	print(val_class_counts)

	print("Training:", train_df.shape)
	print("Validation:", val_df.shape)

	# check no wsi overlap in train and val
	wsi_separated = set(train_df["wsi"]).isdisjoint(set(val_df["wsi"]))
	print("WSIs separated:", wsi_separated)
	assert wsi_separated


test_metadata_path = (raw_data_dir / "camelyonpatch_level_2_split_test_meta.csv")
test_metadata = pd.read_csv(test_metadata_path, index_col=0)

test_metadata["source_split"] = "test"
test_metadata["sample_index"] = test_metadata.index
test_metadata["label"] = (test_metadata["center_tumor_patch"].astype(int))

test_metadata.to_csv(csv_dir / "test.csv", index=False)
