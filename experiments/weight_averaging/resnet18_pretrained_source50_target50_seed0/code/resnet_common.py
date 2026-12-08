"""ImageNet-pretrained ResNet-18 and portable checkpoint helpers."""
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from shared_protocol import DOMAINS, write_json

CLASSES = 345
MODEL = 'torchvision/resnet18'
WEIGHTS = 'ResNet18_Weights.IMAGENET1K_V1'
WEIGHTS_URL = ResNet18_Weights.IMAGENET1K_V1.url
BN_POLICY = 'mean_float_parameters_and_running_stats_max_integer_batch_counter'


# Seed the common source initialization; target training resets the same seed per job.
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Replace ImageNet's classifier with a shared 512-to-345 linear head.
def make_model(pretrained=False):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = resnet18(weights=weights)
    features = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return nn.Sequential(backbone, nn.Linear(features, CLASSES))


# Clone model state to CPU for portable checkpoints.
def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


# Atomically save weights with their scientific identity.
def save_checkpoint(path, state, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save({'state': state, 'metadata': metadata}, temporary)
    temporary.replace(path)


# Restrict deserialization to tensor checkpoint payloads.
def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)
