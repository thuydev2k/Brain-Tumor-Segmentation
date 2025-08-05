import numpy as np
import cv2
import matplotlib.pyplot as plt

from dataset import BrainTumorDataset
from config import ROOT_PATH

def im_torch_to_img_plottable(image, mask):
    image = (image.numpy() * 255.0).astype(np.uint8).transpose(1, 2, 0)
    mask = (mask.numpy() * 255.0).astype(np.uint8).transpose(1, 2, 0)
    return image, mask


def mask_overlayed_img(image, mask, overlay_color_rgb=(255, 0, 0)):
    overlayed_image = image.copy()
    mask = mask.copy()
    mask = np.squeeze(mask, axis=-1)
    color_mask = np.zeros_like(image, dtype=np.uint8)
    color_mask[mask == 255] = overlay_color_rgb
    overlayed_image = cv2.addWeighted(overlayed_image, 1, color_mask, 0.2, 0)
    return overlayed_image

split_name = "train"
annotation_fname = "_annotations.coco.json"

brain_tumor_ds = BrainTumorDataset(root_path=ROOT_PATH, split_name=split_name, annotation_fname=annotation_fname)
brain_tumor_ds

random_indices = np.random.randint(0, len(brain_tumor_ds), 10)

for i, v in enumerate(random_indices):
    img, mask = brain_tumor_ds[v]
    img, mask = im_torch_to_img_plottable(image=img, mask=mask)
    overlayed_img = mask_overlayed_img(image=img, mask=mask, overlay_color_rgb=(255, 0, 0))
    fig, ax = plt.subplots(1, 3, figsize=(10, 10))
    for i in range(3):
        ax[i].set_xticks([])
        ax[i].set_yticks([])
        ax[i].grid(False)
    ax[0].imshow(img)
    ax[1].imshow(mask, cmap='gray')
    ax[2].imshow(overlayed_img)
    plt.show()