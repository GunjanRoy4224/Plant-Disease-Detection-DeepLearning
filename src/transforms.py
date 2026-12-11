from torchvision import transforms as T
from config import CFG

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def get_transforms(representation: str, train: bool):
    rep = representation.lower()
    if rep not in CFG.REPRESENTATIONS:
        raise ValueError(f"Unsupported representation: {representation}")
    ops = [T.Resize(CFG.IMAGE_SIZE)]
    if train:
        ops += [T.RandomHorizontalFlip(p=0.5), T.RandomRotation(15)]
        if rep == "color":
            ops += [T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.02)]
        elif rep == "grayscale":
            ops += [T.ColorJitter(brightness=0.10, contrast=0.10)]
        # Segmented masks are deliberately not color-jittered.
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)
