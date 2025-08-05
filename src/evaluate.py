import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import BrainTumorDataset
from model import SegmentationModel
from augmentation import val_augs
from config import DEVICE, ROOT_PATH

model = SegmentationModel()
model.to(device=DEVICE)

model.load_state_dict(torch.load("best_model.pt"))

def make_inference(idx):
    image, mask = val_data[idx]
    logits_mask = model(image.to(DEVICE).unsqueeze(0))

    pred_mask = torch.sigmoid(logits_mask)
    pred_mask = (pred_mask > 0.5) * 1.0

    return image, mask, pred_mask

split_name = "valid"
annotation_fname = '_annotations.coco.json'
val_data = BrainTumorDataset(root_path=ROOT_PATH, split_name=split_name, annotation_fname=annotation_fname, augmentations=val_augs)
val_data

for i in np.random.randint(0, len(val_data), 5):
    image, mask, pred_mask = make_inference(i)
    
    # Show image
    plt.figure(figsize=(10,3))
    plt.subplot(1,3,1)
    plt.imshow(np.transpose(image, (1,2,0)))
    plt.axis('off')
    plt.title('IMAGE')

    # Show original mask
    plt.subplot(1,3,2)
    plt.imshow(np.transpose(mask, (1,2,0)), cmap='gray')
    plt.axis('off')
    plt.title('GROUND TRUTH')

    # Show predicted mask
    plt.subplot(1,3,3)
    plt.imshow(np.transpose(pred_mask.detach().cpu().squeeze(0), (1,2,0)), cmap='gray')
    plt.axis('off')
    plt.title('PREDICTION')
    plt.show()