import torch.nn as nn
from torchvision import models

def build_model(name: str, num_classes=38, pretrained=True):
    name = name.lower()
    if name == "alexnet":
        weights = models.AlexNet_Weights.DEFAULT if pretrained else None
        model = models.alexnet(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif name == "googlenet":
        weights = models.GoogLeNet_Weights.DEFAULT if pretrained else None
        model = models.googlenet(weights=weights, aux_logits=True, init_weights=False)
        # Torchvision pretrained weights require auxiliary heads during construction
        # and set transform_input=True; preserve transform_input=True when pretrained=False
        # so evaluation and inference match training.
        model.transform_input = True
        model.aux_logits = False
        model.aux1 = None
        model.aux2 = None
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model
