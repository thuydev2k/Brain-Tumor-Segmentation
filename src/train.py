import torch
from tqdm import tqdm

from torch.utils.data import DataLoader
from dataset import BrainTumorDataset
from augmentation import train_augs, val_augs
from model import SegmentationModel
from config import ROOT_PATH, DEVICE, BATCH_SIZE, LR, EPOCHS

split_name = "train"
annotation_fname = '_annotations.coco.json'
train_data = BrainTumorDataset(root_path=ROOT_PATH, split_name=split_name, annotation_fname=annotation_fname, augmentations=train_augs)
train_data

len(train_data)

split_name = "test"
annotation_fname = '_annotations.coco.json'
test_data = BrainTumorDataset(root_path=ROOT_PATH, split_name=split_name, annotation_fname=annotation_fname, augmentations=val_augs)
test_data

len(test_data)

model = SegmentationModel()
model.to(device=DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
optimizer

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True)


print(f"number of batches in train data: {len(train_loader)}")
print(f"number of batches in val data: {len(test_loader)}")

for image, mask in train_loader:
    print(f"size of one batch of images: {image.shape}")
    print(f"size of one batch of masks: {mask.shape}")
    break

def train_model(data_loader , model, optimizer):
    total_loss = 0.0
    model.train()

    for images, masks in tqdm(data_loader):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()
        logits, loss = model(images, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(data_loader)


def eval_model(data_loader, model):
    total_loss = 0.0
    model.eval()

    with torch.no_grad():
        for images, masks in tqdm(data_loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits, loss = model(images, masks)
            total_loss += loss.item()

        return total_loss / len(data_loader)
    
best_test_loss = 1e9

for i in range(EPOCHS):
    train_loss = train_model(train_loader, model, optimizer)
    test_loss = eval_model(test_loader, model)

    if test_loss < best_test_loss:
        torch.save(model.state_dict(), 'best_model.pt')
        print("Model saved")

    print(f"\033[1m\033[92m Epoch {i+1} | Train Loss {(train_loss *100):.2f} % | Test Loss {(test_loss*100):.2f} %]]")

