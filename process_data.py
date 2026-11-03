from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torch.utils.data import ConcatDataset, random_split, WeightedRandomSampler

FREIBURG_ROOT = Path("Data/freiburg_forest_annotated")
TERRAIN_ROOT = Path("Data/terrain_dataset")
IMAGE_SIZE = (320, 320)
IGNORE_INDEX = 255
FREIBURG_COLORS = {
    (0, 0, 0): 2,           # Obstacle
    (170, 170, 170): 1,     # Trail
    (0, 120, 255): 3,       # Sky
    (0, 255, 0): 0,         # Grass -> vegetation
    (102, 102, 51): 0,      # Vegetation -> vegetation
    (0, 60, 0): 0,          # Tree -> vegetation
}
CLASS_NAMES = {
    0: "vegetation",
    1: "trail",
    2: "obstacle",
    3: "sky",
    255: "ignore",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

def normalized_stem(path):
    stem = path.stem
    for suffix in ("_mask", "_Clipped"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    return stem

def get_freiburg_pairs(split):
    rgb_dir = FREIBURG_ROOT / split / "rgb"
    mask_dir = FREIBURG_ROOT / split / "GT_color"

    if not rgb_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Missing rgb or GT_color directory for split: {split}"
        )

    images_by_stem = {
        normalized_stem(p): p
        for p in rgb_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    pairs = []
    for mask_path in sorted(mask_dir.iterdir()):
        if not mask_path.is_file() or mask_path.suffix.lower() not in IMAGE_EXTS:
            continue

        image_path = images_by_stem.get(normalized_stem(mask_path))
        if image_path is not None:
            pairs.append((image_path, mask_path))

    return pairs

def convert_freiburg_mask(mask_image):
    rgb = np.asarray(mask_image.convert("RGB"))

    target = np.full(
        rgb.shape[:2],
        IGNORE_INDEX,
        dtype=np.uint8
    )

    for color, class_id in FREIBURG_COLORS.items():
        matches = np.all(rgb == color, axis=2)
        target[matches] = class_id

    return target

class FreiburgDataset(Dataset):
    def __init__(self, split, image_size=IMAGE_SIZE):
        self.pairs = get_freiburg_pairs(split)
        self.image_size = image_size

        if not self.pairs:
            raise RuntimeError(f"No matched Freiburg pairs found for {split}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]

        image = Image.open(image_path).convert("RGB")
        mask = Image.fromarray(
            convert_freiburg_mask(Image.open(mask_path))
        )

        image = TF.resize(image, list(self.image_size))
        mask = TF.resize(
            mask,
            list(self.image_size),
            interpolation=TF.InterpolationMode.NEAREST,
        )

        image = TF.to_tensor(image)
        mask = torch.from_numpy(
            np.array(mask, dtype=np.int64).copy()
        )

        return image, mask

class TerrainSenseDataset(Dataset):
    def __init__(self, split, image_size=IMAGE_SIZE):
        self.image_dir = TERRAIN_ROOT / split / "images"
        self.label_dir = TERRAIN_ROOT / split / "labels"
        self.image_size = image_size

        if not self.image_dir.is_dir() or not self.label_dir.is_dir():
            raise FileNotFoundError(
                f"Missing TerrainSense images or labels for {split}"
            )

        self.samples = []
        for image_path in sorted(self.image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue

            label_path = self.label_dir / f"{image_path.stem}.txt"
            if label_path.is_file():
                self.samples.append((image_path, label_path))

        if not self.samples:
            raise RuntimeError(
                f"No TerrainSense image/label pairs found for {split}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label_path = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Unknown by default: a missing box is not proof of background.
        target = np.full(
            (height, width), IGNORE_INDEX, dtype=np.uint8
        )

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise ValueError(
                        f"Unexpected YOLO annotation in {label_path}: {line}"
                    )

                class_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])

                # TerrainSense IDs: obstacle=0, person=1,
                # pothole=2, vehical=3.
                if class_id not in (0, 1, 2, 3):
                    continue

                x1 = max(0, int((cx - bw / 2) * width))
                y1 = max(0, int((cy - bh / 2) * height))
                x2 = min(width, int((cx + bw / 2) * width))
                y2 = min(height, int((cy + bh / 2) * height))

                if x2 > x1 and y2 > y1:
                    target[y1:y2, x1:x2] = 2

        image = TF.resize(image, list(self.image_size))
        mask = Image.fromarray(target)
        mask = TF.resize(
            mask,
            list(self.image_size),
            interpolation=TF.InterpolationMode.NEAREST,
        )

        image = TF.to_tensor(image)
        mask = torch.from_numpy(
            np.array(mask, dtype=np.int64).copy()
        )

        return image, mask

def load_training_data():
    '''
    Load the training data for freiburg and terrainsense
    Split the freiburg training data into 80% training, 20% validation
    '''
    freiburg_train = FreiburgDataset("train")

    freiburg_train_size = int(0.8 * len(freiburg_train))
    freiburg_val_size = len(freiburg_train) - freiburg_train_size

    freiburg_train, freiburg_valid = random_split(
        freiburg_train,
        [freiburg_train_size, freiburg_val_size],
        generator=torch.Generator().manual_seed(42)
    )
    terrain_train = TerrainSenseDataset("train")

    combined_train = ConcatDataset([
        freiburg_train,
        terrain_train
    ])

    # Assign weights to each dataset
    freiburg_weights = [1.0 / len(freiburg_train)] * len(freiburg_train)
    terrain_weights = [1.0 / len(terrain_train)] * len(terrain_train)
    sample_weights = freiburg_weights + terrain_weights

    # Sample equally from both datasets
    balanced_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=2 * max(len(freiburg_train), len(terrain_train)),
        replacement=True
    )

    training_data = DataLoader(
        combined_train,
        batch_size=12,
        sampler=balanced_sampler,
        pin_memory=torch.cuda.is_available()
    )

    freiburg_validation_data = DataLoader(
        freiburg_valid,
        batch_size=12,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    return training_data, freiburg_validation_data
