import os

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from imagenet_resnet_infer import idx2label, model, preprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "imagenet_samples")

# preprocess.transforms = [Resize, CenterCrop, ToTensor, Normalize]
to_crop = transforms.Compose(preprocess.transforms[:2])
MEAN = torch.tensor(preprocess.transforms[3].mean).view(1, 3, 1, 1)
STD = torch.tensor(preprocess.transforms[3].std).view(1, 3, 1, 1)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS is opt-in: recent torch builds crash on older macOS (e.g. 14.2).
    if os.environ.get("USE_MPS") == "1" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device):
    return model.to(device)


def load_labels():
    return idx2label


def list_images():
    """Sorted image paths. Accepts flat files or 1 folder per class."""
    paths = []
    for name in sorted(os.listdir(SAMPLES_DIR)):
        p = os.path.join(SAMPLES_DIR, name)
        if os.path.isdir(p):
            files = sorted(f for f in os.listdir(p) if not f.startswith("."))
            paths.append(os.path.join(p, files[0]))
        elif name.lower().endswith((".jpeg", ".jpg", ".png")):
            paths.append(p)
    return paths


def load_image(path):
    """
    Return the 224x224 center crop as a float array (H, W, 3) in [0, 1].
    """
    img = to_crop(Image.open(path).convert("RGB"))
    return np.asarray(img, dtype=np.float32) / 255.0


def normalize(x):
    """x: (N, 3, H, W) tensor in [0, 1] -> normalized model input."""
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict_proba(model, images, device, batch_size=100):
    """images: (N, H, W, 3) array in [0, 1] -> (N, 1000) softmax probabilities."""
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch_size]))
        x = x.permute(0, 3, 1, 2).float().to(device)
        out.append(torch.softmax(model(normalize(x)), dim=1).cpu())
    return torch.cat(out).numpy()
