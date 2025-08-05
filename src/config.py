import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 10
LR = 0.001
BATCH_SIZE = 32

ENCODER = "timm-efficientnet-b0"
WEIGHTS = 'imagenet'

ROOT_PATH = "data"