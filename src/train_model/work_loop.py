import time
from pathlib import Path

import torch
import torchvision
from torch import nn

from configuration import configuration
from dataset import loader_train, loader_val
from model import load_checkpoint, save_checkpoint
from train_model.train import train_one_epoch, transfer_learning, validation


def train_loop(
    model: nn.Module | torchvision.models.MobileNetV2,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    mode: str,
) -> None:
    best_loss = float("inf")
    start_epoch = 0
    retrainig_count = 0
    checkpoint = None

    if mode == "train":
        checkpoint = load_checkpoint()
    elif mode == "transfer_learning":
        checkpoint = load_checkpoint(Path("./transfer_model.pt"))

    if checkpoint is not None:
        start_epoch = checkpoint["epoch"]
        best_loss = checkpoint["best_loss"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    for _epoch in range(start_epoch, configuration["last_epoch"]):
        if retrainig_count >= 3:
            print("model is retrained")
            break

        start = time.perf_counter()
        print(f"---------------Epoch: {_epoch + 1}--------------------")
        if mode == "train":
            train_one_epoch(
                loader=loader_train,
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                mode=mode,
            )
        elif mode == "transfer_learning":
            transfer_learning(
                loader=loader_train,
                model=model,
                optimizer=optimizer,
                criterion=criterion,
            )

        elapsed = time.perf_counter() - start
        throughput = len(loader_train) / elapsed
        print(f"{elapsed:.2f} s/epoch. {throughput:.2}/sec")

        loss = validation(loader=loader_val, model=model, criterion=criterion)

        if loss < best_loss:
            best_loss = loss
            if mode == "train":
                save_checkpoint(_epoch, model, optimizer, best_loss)
            elif mode == "transfer_learning":
                save_checkpoint(
                    _epoch, model, optimizer, best_loss, Path("./transfer_model.pt")
                )
            retrainig_count = 0
        else:
            retrainig_count += 1

        scheduler.step()


if __name__ == "__main__":
    pass
