from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from configuration import configuration, generator, get_device
from type.type import CheckpointType


class Baseline(nn.Module):
    def __init__(self) -> None:
        super().__init__()


class ModelCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()

        self.layer_one = nn.Conv2d(3, 32, 3, device=get_device)
        nn.init.kaiming_normal_(
            self.layer_one.weight,
            mode="fan_in",
            nonlinearity="relu",
            generator=generator,
        )
        if self.layer_one.bias is not None:
            nn.init.zeros_(self.layer_one.bias)
        self.batch_norm_one = nn.BatchNorm2d(32, device=get_device)
        self.gelu = nn.GELU()

        self.layer_two = nn.Conv2d(32, 64, 3, device=get_device)
        nn.init.kaiming_normal_(
            self.layer_two.weight,
            mode="fan_in",
            nonlinearity="relu",
            generator=generator,
        )
        if self.layer_two.bias is not None:
            nn.init.zeros_(self.layer_two.bias)

        self.batch_norm_two = nn.BatchNorm2d(64, device=get_device)
        self.pooling = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)

        self.head = nn.LazyLinear(num_classes, device=get_device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_one(x)
        x = self.batch_norm_one(x)
        x = self.gelu(x)

        x = self.layer_two(x)
        x = self.batch_norm_two(x)
        x = self.gelu(x)

        x = self.pooling(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.head(x)

        return x


class TrashDataset(Dataset):
    def __init__(self, paths, labels, transform=None) -> None:
        super().__init__()

        self.paths = paths
        self.labels = labels

        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple:
        image = Image.open(self.paths[index]).convert("RGB")
        label = self.labels[index]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: float,
    path: Path = Path("best_model.pt"),
) -> None:
    print("Best-loss update: ", loss)

    checkpoint: CheckpointType = {
        # --- 1. Architecture ---
        "architecture": "trashNet",
        "model_config": {
            "num_classes": configuration["model_config"]["num_classes"],
            "dropout": configuration["model_config"]["dropout"],
        },
        "model": model.state_dict(),
        "class_names": [
            "Cardboard",
            "Glass",
            "Metal",
            "Paper",
            "Plastic",
            "Food Organics",
            "Miscellaneous Trash",
            "Textile Trash",
            "Vegetation",
        ],
        "input_size": configuration["input_size"],
        "normalize": {
            "mean": configuration["normalize"]["mean"],
            "std": configuration["normalize"]["std"],
        },
        # --- 2. Continue study ---
        "epoch": epoch + 1,
        "best_loss": loss,
        "optimizer": optimizer.state_dict(),
    }

    torch.save(checkpoint, path)

    print(f"Checkpoint save to {path}")


def load_checkpoint(path: Path = Path("best_model.pt")) -> CheckpointType | None:

    if path.exists():
        checkpoint: CheckpointType = torch.load(path, get_device, weights_only=True)
    else:
        return None

    print("Checkpoint load  success")

    return checkpoint


def get_dict_data(path: Path) -> tuple[list, list]:
    path = Path(path)

    class_names = sorted(p.name for p in path.iterdir() if p.is_dir())
    number_columns = [p for p in range(len(class_names))]
    dict_columns = dict(zip(class_names, number_columns))

    paths = []
    labels = []
    for class_name in class_names:
        class_dir = path / class_name

        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(img_path)
                labels.append(dict_columns[class_name])

    return paths, labels


if __name__ == "__main__":
    pass
