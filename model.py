import torch
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

def load_model():
    """
    Loads a DeepLabV3 segmentation model with a Resnet50 CNN with default weights

    Creates a final output layer with 4 output classes
    """
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)

    model.classifier[4] = torch.nn.Conv2d(256, 4, 1)
    model.aux_classifier[4] = torch.nn.Conv2d(256, 4, 1)

    # Freeze all layers
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Unfreeze 4th layer
    for param in model.backbone.layer4.parameters():
        param.requires_grad = True

    return model
