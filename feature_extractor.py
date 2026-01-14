import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights

class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        weights = VGG19_Weights.DEFAULT
        vgg = vgg19(weights=weights)
        self.features = nn.Sequential(*list(vgg.features[:18]))
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.features(x)
