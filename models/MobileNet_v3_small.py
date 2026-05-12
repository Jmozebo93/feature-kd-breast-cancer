import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

class MobileNetV3Small(nn.Module):
    def __init__(self, num_classes=2):
        super(MobileNetV3Small, self).__init__()
        # Load the pre-trained MobileNetV3-Small model
        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT) # Changed from pretrained=True to weights=MobileNet_V3_Small_Weights.DEFAULT to match the latest torchvision API
        # Modify the classifier to match the number of output classes
        self.model.classifier[3] = nn.Linear(self.model.classifier[3].in_features, num_classes)

    def forward(self, x):
        return self.model(x)