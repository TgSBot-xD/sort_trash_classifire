from pathlib import Path

import torch
import torchvision
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torchvision import transforms
from torchvision.transforms import v2

from configuration import configuration, get_device
from model import load_checkpoint


# TODO: DELETE OR REBUILT
def test_work(
    X: torch.Tensor,
    y: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
) -> None:
    for _ in range(epochs):
        X = X.to(get_device)
        y = y.to(get_device)

        optimizer.zero_grad()
        model.train()

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        print("Loss: ", loss.item())


def train_one_epoch(
    loader: torch.utils.data.DataLoader,
    model: nn.Module | torchvision.models.MobileNetV2,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    mode: str = "train",
) -> None:
    print("-----------Train-----------")
    if mode == "transfer_learning":
        model.eval()
        model.classifier.train()
    else:
        model.train()

    total_batches = len(loader)

    for batch_index, (X, y) in enumerate(loader):
        X = X.to(get_device)
        y = y.to(get_device)

        optimizer.zero_grad()

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 0.5)

        optimizer.step()
        remaining = total_batches - (batch_index + 1)

        if remaining <= 3:
            print("Loss: ", loss.item())


def transfer_learning(
    loader: torch.utils.data.DataLoader,
    model: torchvision.models.MobileNetV2,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> None:
    print("-----------Train-----------")
    model.train()
    model.features.eval()

    total_batches = len(loader)

    for batch_index, (X, y) in enumerate(loader):
        X = X.to(get_device)
        y = y.to(get_device)

        optimizer.zero_grad()

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 0.5)

        optimizer.step()
        remaining = total_batches - (batch_index + 1)

        if remaining <= 3:
            print("Loss: ", loss.item())


def validation(
    loader: torch.utils.data.DataLoader,
    model: nn.Module,
    criterion: nn.Module,
) -> float:
    print("-----------Validation-----------")
    model.eval()
    torch.inference_mode()
    y_true = []
    y_pred = []
    all_loss = []

    for X, y in loader:
        X = X.to(get_device)
        y = y.to(get_device)
        model.eval()

        logits = model(X)
        loss = criterion(logits, y)

        all_loss.append(loss.item())
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    best_loss = sum(all_loss) / len(loader.dataset)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=sorted(configuration["target_list"]),
        zero_division=0,
    )

    best_loss = sum(all_loss) / len(all_loss)

    print("Loss: ", best_loss)
    print("Accuracy: ", accuracy)
    print("Confushed Matrix: ", cm)
    print("Macro_f1: ", macro_f1)
    print("Report: ", report)

    return best_loss


# TODO: REBUILD or DELETE this function
def finaly_test(
    loader: torch.utils.data.DataLoader,
    model: nn.Module,
    criterion: nn.Module,
) -> None:
    print("-----------Test-----------")
    model.eval()
    torch.inference_mode()

    y_true = []
    y_pred = []
    all_loss = []

    for X, y in loader:
        X = X.to(get_device)
        y = y.to(get_device)
        model.eval()

        logits = model(X)
        loss = criterion(logits, y)

        all_loss.append(loss.item())
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=sorted(configuration["target_list"]),
        zero_division=0,
    )

    print("Loss: ", sum(all_loss) / len(all_loss))
    print("Accuracy: ", accuracy)
    print("Confushed Matrix: ", cm)
    print("Macro_f1: ", macro_f1)
    print("Report: ", report)


def mode_prediction(
    photo: Path,
    model: nn.Module,
) -> None:
    print("-----------Prediction-----------")
    model.eval()

    checkpoint = load_checkpoint()

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    image = Image.open(photo).convert("RGB")
    transform = transforms_image_baseline(image)

    transform = transform.unsqueeze(dim=0)

    with torch.inference_mode():
        y_pred = model(transform)

        probability = torch.softmax(y_pred, dim=1)
        prediction = torch.argmax(y_pred, dim=1)

        prediction_label = configuration["target_list"][prediction]

    print(probability, prediction_label, prediction)


transforms_image_train_aug = transforms.Compose(
    [
        v2.Resize((configuration["input_size"][0], configuration["input_size"][1])),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(0.1, 0.1, 0.1, 0),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=configuration["normalize"]["mean"],
            std=configuration["normalize"]["std"],
        ),
    ]
)

transforms_image_baseline = transforms.Compose(
    [
        v2.Resize((configuration["input_size"][0], configuration["input_size"][1])),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=configuration["normalize"]["mean"],
            std=configuration["normalize"]["std"],
        ),
    ]
)

if __name__ == "__main__":
    pass
