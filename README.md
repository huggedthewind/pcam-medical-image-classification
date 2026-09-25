# PCam Medical Image Classification

University project for AI-theme III: Image Classification in Medical Field.

## Project goal

Develop and evaluate a convolutional neural network for binary classification
of histopathology image patches as containing or not containing metastatic
tissue.

The system is intended as a computer-aided support tool for flagging suspicious
patches for review by a pathologist, not as an autonomous diagnostic system.

## Dataset

PatchCamelyon (PCam):

- 327,680 RGB image patches
- Image size: 96 × 96 pixels
- Binary labels: metastatic tissue present or absent
- Derived from CAMELYON16 lymph-node whole-slide images
- Official source: https://github.com/basveeling/pcam
- Dataset mirror: https://zenodo.org/records/2546921

The dataset files are stored locally under `data/raw/` and are excluded from Git.

## Project structure

- `args.py`: pipeline configuration and hyperparameters
- `main.py`: coordinates five-fold training
- `dataset.py`: image reading and dataset class
- `model.py`: neural-network architecture
- `trainer.py`: training and validation loops
- `utils.py`: reusable helper functions
- `evaluate.py`: final test evaluation, metrics, and visualizations
- `data/`: local dataset and generated split files
- `sessions/`: trained model checkpoints
- `figures/`: project visualizations

## Environment

- Python 3.12
- PyTorch
- torchvision
- h5py
- pandas
- scikit-learn
- matplotlib
- seaborn