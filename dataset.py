from __future__ import annotations

from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# return two independently augmented views of one image for SupConLoss
class TwoCropsTransform:
    def __init__(self, base_transform: Callable):
        self.base_transform = base_transform

    def __call__(self, image: Image.Image):
        return self.base_transform(image), self.base_transform(image)


def build_transform(image_size, train: bool, two_crops: bool=False, crop_scale: tuple|None=None):
    if train and two_crops:
        # stronger augmentation for SupCon's two-view contrastive signal
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=crop_scale),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif train:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    return TwoCropsTransform(transform) if two_crops else transform


class SeaTurtleReIDDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"]), row["identity"], row["image_path"]


def prepare_dataframes(data_dir, metadata_dir):
    df = pd.read_csv(metadata_dir)

    codes, uniques = pd.factorize(df["identity"], sort=True)
    df["label"] = codes
    num_classes = len(uniques)

    # Normalize separators so Windows-style paths in the CSV still load on Linux.
    df["image_path"] = df["path"].apply(lambda p: str(data_dir / str(p).replace("\\", "/")))

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    return train_df, val_df, test_df, num_classes


if __name__ == "__main__":
    import wildlife_datasets

    cls = wildlife_datasets.datasets.SeaTurtleIDHeads
    cls.get_data(config.DATA_DIR)
    meta = cls(config.DATA_DIR).df
    meta["date"] = pd.to_datetime(meta["date"])
    print(f"Identities: {meta['identity'].nunique()}")

    rows = []
    for identity, group in meta.groupby("identity"):
        group = group.sort_values("date")   

        n = len(group)     
        if n < 3: group["split"] = "train"
        else:
            n_train = max(1, int(round(config.TRAIN_VAL_TEST_RATIO[0] * n)))
            n_val = max(1, int(round(config.TRAIN_VAL_TEST_RATIO[1] * n)))
            splits = ["train"] * n_train + ["val"] * n_val
            splits += ["test"] * max(0, n - len(splits))
            group["split"] = splits[:n]
        rows.append(group)
    meta = pd.concat(rows)

    config.METADATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(config.METADATA_DIR, index=False)
    print(f"Wrote {len(meta)} rows to {config.METADATA_DIR}")
    print(meta["split"].value_counts().to_string())