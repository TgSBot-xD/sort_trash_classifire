from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from configuration import configuration, generator
from initial_spec import initial_spec_project
from model import (
    ModelCNN,
    TrashDataset,
    get_dict_data,
    load_checkpoint,
    save_checkpoint,
)
from train import (
    finaly_test,
    train_one_epoch,
    transforms_image_baseline,
    transforms_image_train_aug,
    validation,
)

paths, label = get_dict_data(Path("./data"))
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    paths, label, test_size=0.30, stratify=label, random_state=configuration["seed"]
)
validation_paths, test_paths, validation_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    shuffle=False,
    random_state=configuration["seed"],
)

dataset_train = TrashDataset(train_paths, train_labels, transforms_image_baseline)
dataset_train_aut = TrashDataset(train_paths, train_labels, transforms_image_train_aug)
dataset_validation = TrashDataset(
    validation_paths, validation_labels, transforms_image_baseline
)
dataset_test = TrashDataset(test_paths, test_labels, transforms_image_baseline)

loader_train = DataLoader(dataset_train, 18, shuffle=True, generator=generator)
loader_val = DataLoader(dataset_validation, 18, shuffle=False, generator=generator)
loader_test = DataLoader(dataset_test, 18, shuffle=False, generator=generator)

model = ModelCNN(num_classes=configuration["model_config"]["num_classes"])
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=configuration["optimizer"]["learning_rate"],
    weight_decay=configuration["optimizer"]["weight_decay"],
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.1)


if __name__ == "__main__":
    initial_spec_project()

    best_loss = float("inf")
    start_epoch = 0
    checkpoint = load_checkpoint()
    if checkpoint is not None:
        start_epoch = checkpoint["epoch"]
        best_loss = checkpoint["best_loss"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    for _epoch in range(start_epoch, configuration["last_epoch"]):
        print(f"---------------Epoch: {_epoch + 1}--------------------")
        train_one_epoch(
            loader=loader_train,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
        )

        loss = validation(loader=loader_val, model=model, criterion=criterion)

        if loss < best_loss:
            best_loss = loss
            save_checkpoint(_epoch, model, optimizer, best_loss)

        if _epoch // 3 == 0:
            scheduler.step()

    finaly_test(loader=loader_test, model=model, criterion=criterion)
    save_checkpoint(
        configuration["last_epoch"],
        model,
        optimizer,
        best_loss,
        Path("baseline_model.pt"),
    )
