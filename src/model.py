from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2

from src.type import Checkpoint


class baseline(nn.Module):
    def __init__(self) -> None:
        super().__init__()


class Model_Cnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.layer_one = nn.Conv2d(3, 16, 3)
        self.gelu = nn.GELU()
        self.layer_two = nn.Conv2d(16, 32, 3)
        self.pooling = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten()
        self.head = nn.LazyLinear(6)

    def forward(self, x: torch.Tensor):
        x = self.layer_one(x)
        x = self.gelu(x)
        x = self.layer_two(x)
        x = self.gelu()
        x = self.pooling(x)
        x = self.flatten(x)
        x = self.head(x)

        return x


class Trash_Dataset(Dataset):
    def __init__(self, paths, labels, transform=None) -> None:
        super().__init__()

        self.paths = paths
        self.labels = labels

        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index) -> tuple:
        image = Image.open(self.paths[index]).convert("RGB")
        label = self.labels[index]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epoch: int,
    loss: torch.Tensor,
    path: Path = Path("best_model.pt"),
) -> None:
    checkpoint: Checkpoint = {
        "epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "criterion": criterion.state_dict(),
        "best_loss": loss.item(),
    }

    torch.save(checkpoint, path)


def load_checkpoint(path: Path = Path("best_model.pt")):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint: Checkpoint = torch.load(path, device, weights_only=False)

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


transform_image_train = transforms.Compose(
    [
        v2.Resize((256, 256)),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation((-15, 15), v2.InterpolationMode.BILINEAR),
        v2.ColorJitter(0.2, 0.2, 0.1),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)

transform_image_validation = transforms.Compose(
    [
        v2.Resize((128, 128)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


if __name__ == "__main__":
    pass
