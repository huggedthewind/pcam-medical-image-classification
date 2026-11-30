import torchvision.models as models
import torch


class PCamClassifier(torch.nn.Module):
	def __init__(self, backbone):
		super(PCamClassifier, self).__init__()

		if backbone == 'resnet18':
			self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
		elif backbone == 'resnet34':
			self.model = models.resnet34()
		else:
			self.model = models.resnet50()

		number_of_features = self.model.fc.in_features
		self.model.fc = torch.nn.Linear(number_of_features, 2)

	def forward(self, x):
		return self.model(x)
