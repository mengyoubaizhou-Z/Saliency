"""TranSalNet_Dense, adapted from LJOVO/TranSalNet (MIT, see LICENSE.TranSalNet).

Layer names follow the authors' SALICON state dict. PyTorch's scaled dot-product
attention implements the same attention operation using memory-efficient kernels.
"""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import densenet161


ARCHITECTURE = "transalnet_dense"
INPUT_SIZE = (288, 384)
PROJECT = Path(__file__).resolve().parent
AUTHOR_WEIGHTS = PROJECT / "weights" / "TranSalNet_Dense.pth"
BEST_CHECKPOINT = PROJECT / "runs" / "transalnet_dense_earlystop" / "best.pt"


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def split_heads(self, tensor):
        batch, tokens, width = tensor.shape
        return tensor.reshape(batch, tokens, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, tokens):
        q = self.split_heads(self.query(tokens))
        k = self.split_heads(self.key(tokens))
        v = self.split_heads(self.value(tokens))
        context = F.scaled_dot_product_attention(q, k, v)
        return self.out(context.transpose(1, 2).reshape_as(tokens))


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        for layer in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.normal_(layer.bias, std=1e-6)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.ffn_norm = nn.LayerNorm(width, eps=1e-6)
        self.ffn = Mlp(width)

    def forward(self, tokens):
        tokens = tokens + self.attn(self.attention_norm(tokens))
        return tokens + self.ffn(self.ffn_norm(tokens))


class TransformerEncoder(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.layer = nn.Sequential(Block(width, heads), Block(width, heads))
        self.encoder_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, tokens):
        return self.encoder_norm(self.layer(tokens))


class TransEncoder(nn.Module):
    def __init__(self, channels, width, heads, token_count):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(channels, width, 1)
        self.position_embeddings = nn.Parameter(torch.zeros(1, token_count, width))
        self.transformer_encoder = TransformerEncoder(width, heads)

    def forward(self, features):
        patches = self.patch_embeddings(features)
        tokens = patches.flatten(2).transpose(1, 2) + self.position_embeddings
        return self.transformer_encoder(tokens).transpose(1, 2).reshape_as(patches)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Use denseblock2/3/4 before the transitions or the final norm5.
        self.encoder = nn.ModuleList(list(densenet161(weights=None).features.children())[:-1])

    def forward(self, image):
        stages = []
        for idx, layer in enumerate(self.encoder):
            image = layer(image)
            if idx in (6, 8, 10):
                stages.append(image)
        return stages


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.TransEncoder1 = TransEncoder(2208, 768, 12, 9 * 12)
        self.TransEncoder2 = TransEncoder(2112, 768, 12, 18 * 24)
        self.TransEncoder3 = TransEncoder(768, 512, 8, 36 * 48)
        channels = (768, 768, 512, 256, 128, 64, 32, 1)
        for level, (src, dst) in enumerate(zip(channels, channels[1:]), start=1):
            setattr(self, f"conv{level}", nn.Conv2d(src, dst, 3, padding=1))
            if level < 7:
                setattr(self, f"batchnorm{level}", nn.BatchNorm2d(dst))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, stages):
        fine, middle, coarse = stages
        x = self.up(F.relu(self.batchnorm1(self.conv1(self.TransEncoder1(coarse)))))
        x = F.relu(x * self.TransEncoder2(middle))
        x = self.up(F.relu(self.batchnorm2(self.conv2(x))))
        x = F.relu(x * self.TransEncoder3(fine))
        x = self.up(F.relu(self.batchnorm3(self.conv3(x))))
        x = self.up(F.relu(self.batchnorm4(self.conv4(x))))
        x = self.up(F.relu(self.batchnorm5(self.conv5(x))))
        x = F.relu(self.batchnorm6(self.conv6(x)))
        return torch.sigmoid(self.conv7(x).float())


class TranSalNet(nn.Module):
    """DenseNet-161 and a three-stage Transformer saliency decoder."""

    architecture = ARCHITECTURE

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, images):
        if tuple(images.shape[-2:]) != INPUT_SIZE:
            raise ValueError(f"{self.architecture} expects input (H, W) = {INPUT_SIZE}")
        return self.decoder(self.encoder(images))
