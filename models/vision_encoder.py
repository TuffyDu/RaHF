import torch
from torch import nn
import timm


class VisionEncoderBase(nn.Module):
    def __init__(self):
        super().__init__()


class ResNet50(VisionEncoderBase):
    def __init__(self):
        super().__init__()
        model = timm.create_model("resnet50", pretrained=True)
        self.visual_encoder = nn.Sequential(*(list(model.children())[:-2]))

    def forward(self, img):
        output = self.visual_encoder(img)
        return output


class DenseNet121(VisionEncoderBase):
    def __init__(self):
        super().__init__()
        model = timm.create_model("densenet121", pretrained=True)
        self.visual_encoder = nn.Sequential(*(list(model.children())[:-1]))

    def forward(self, img):
        output = self.visual_encoder(img)
        out = torch.flatten(output, start_dim=2).transpose(1, 2).contiguous()
        return out


class ConvNeXtT(VisionEncoderBase):
    def __init__(self):
        super().__init__()
        model = timm.create_model("convnext_tiny", pretrained=True)
        self.visual_encoder = nn.Sequential(*(list(model.children())[:-2]))

    def forward(self, img):
        output = self.visual_encoder(img)
        out = torch.flatten(output, start_dim=2).transpose(1, 2).contiguous()
        return out


def vision_encoder(config, **kwargs):
    encoder_name = config['model']['Vision_encoder']['name']

    if encoder_name == 'ResNet50':
        return ResNet50()
    elif encoder_name == 'DenseNet121':
        return DenseNet121()
    elif encoder_name == 'ConvNeXtT':
        return ConvNeXtT()
    else:
        raise ValueError(f"Unsupported vision encoder: {encoder_name}")
