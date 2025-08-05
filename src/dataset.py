import torch
import cv2
import numpy as np
import os

from torch.utils.data import Dataset
from pycocotools.coco import COCO

class BrainTumorDataset(Dataset):
    def __init__(self, root_path, split_name, annotation_fname, augmentations=None):
        self.root_path = root_path
        self.split_name = split_name
        self.annotation_fname = annotation_fname
        self.augmentations = augmentations
        self.full_path_annotation_file = os.path.join(self.root_path, self.split_name, self.annotation_fname)
        self.full_path_img_dir = os.path.join(self.root_path, self.split_name)
        self.coco = COCO(self.full_path_annotation_file)
        self.img_ids = self.coco.getImgIds()

    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, index):
        img_info = self.coco.loadImgs(self.img_ids[index])[0]
        img_fname = img_info["file_name"]
        height, width = img_info["height"], img_info['width']

        img_bgr = cv2.imread(os.path.join(self.full_path_img_dir, img_fname))
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (height, width))

        ann_ids = self.coco.getAnnIds(img_info["id"])
        anns = self.coco.loadAnns(ann_ids)

        mask = np.zeros((height, width), dtype=np.uint8)
        for ann in anns:
            mask |= self.coco.annToMask(ann=ann)

        mask = np.expand_dims(mask, axis=-1)

        if self.augmentations:
            data = self.augmentations(image=image, mask=mask)
            image = data["image"]
            mask = data["mask"]
        
        image = np.transpose(image, axes=(2, 0, 1)).astype(np.float32)
        mask = np.transpose(mask, axes=(2, 0, 1)).astype(np.float32)

        image = torch.from_numpy(image) / 255.0
        mask = torch.round(torch.from_numpy(mask))
        return image, mask