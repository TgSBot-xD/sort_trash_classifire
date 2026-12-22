import time

import torch
from torch import nn

from configuration import configuration
from dataset import loader_train, loader_val
from model import load_checkpoint, save_checkpoint
from train_model.train import train_one_epoch, validation


def train_loop(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
) -> None:
    best_loss = float("inf")
    start_epoch = 0
    retrainig_count = 0
    checkpoint = load_checkpoint()

    if checkpoint is not None:
        start_epoch = checkpoint["epoch"]
        best_loss = checkpoint["best_loss"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    for _epoch in range(start_epoch, configuration["last_epoch"]):
        if retrainig_count >= 2:
            print("model is retrained")
            break

        start = time.perf_counter()
        print(f"---------------Epoch: {_epoch + 1}--------------------")
        train_one_epoch(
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
            save_checkpoint(_epoch, model, optimizer, best_loss)
            retrainig_count = 0
        else:
            retrainig_count += 1

        scheduler.step()


if __name__ == "__main__":
    pass
