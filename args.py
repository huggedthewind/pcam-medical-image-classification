import argparse

def get_args():
	parser = argparse.ArgumentParser(description="PCam medical image classification training options.")

	parser.add_argument('-backbone', type=str, default='resnet18', choices=['resnet18', 'resnet34', 'resnet50'])
	parser.add_argument('-output_dir', type=str, default='sessions')
	parser.add_argument('-csv_dir', type=str, default='data/csvs')
	parser.add_argument('-raw_data_dir', type=str, default='data/raw')
	parser.add_argument('-epochs', type=int, default=20)
	parser.add_argument('-bs', type=int, default=16, choices=[16, 32, 64, 128])
	parser.add_argument('-lr', type=float, default=1e-3, choices=[1e-4, 1e-3])
	parser.add_argument('-wd', type=float, default=1e-5, choices=[1e-4, 1e-5, 1e-7])
	parser.add_argument('-fold', type=int, default=None, choices=range(5))

	args = parser.parse_args()

	return args
