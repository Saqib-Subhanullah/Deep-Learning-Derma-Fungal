from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Linear(48 * 16, classes)

    def forward(self, image):
        return self.classifier(self.pool(self.features(image)).flatten(1))


def build(name, classes, pretrained=False):
    if name == "cnn":
        model = SmallCNN(classes)
        return model, model.features[-1]

    from torchvision import models

    factories = {
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
        "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights),
        "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights),
        "resnet50": (models.resnet50, models.ResNet50_Weights),
        "densenet121": (models.densenet121, models.DenseNet121_Weights),
    }
    factory, weights = factories[name]
    model = factory(weights=weights.DEFAULT if pretrained else None)
    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model, model.layer4[-1]
    if name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, classes)
        return model, model.features.norm5
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model, model.features[-1]

