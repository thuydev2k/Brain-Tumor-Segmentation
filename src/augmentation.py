import albumentations as A 

train_augs = A.Compose([
    A.Resize(320, 320),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5)
], is_check_shapes=False)


val_augs = A.Compose([
    A.Resize(320, 320)
], is_check_shapes=False)


print(train_augs)
print()
print(val_augs)