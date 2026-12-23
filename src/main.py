from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v2

from configuration import configuration
from dataset import loader_test
from initial_spec import initial_spec_project
from model import ModelCNN, load_checkpoint
from parse_data import parse_args
from train_model.train import finaly_test, mode_prediction, test_work
from train_model.work_loop import train_loop

model = ModelCNN(num_classes=configuration["model_config"]["num_classes"])
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=configuration["optimizer"]["learning_rate"],
    weight_decay=configuration["optimizer"]["weight_decay"],
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=configuration["last_epoch"], eta_min=1e-6
)


if __name__ == "__main__":
    args = parse_args()

    initial_spec_project()

    if args.test_train:
        features, labels = next(iter(loader_test))
        test_work(
            X=features,
            y=labels,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            epochs=20,
        )

    if args.mode == "train":
        train_loop(model, optimizer, criterion, scheduler, mode=args.mode)

    elif args.mode == "predict":
        mode_prediction(Path("./photo.jpg"), model)

    elif args.mode == "transfer_learning":
        model = mobilenet_v2()
        with torch.no_grad():
            model.features.requires_grad_(False)

        head = nn.LazyLinear(6)
        model.classifier[1] = head

        trainable_params = [p for p in model.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=configuration["optimizer"]["learning_rate"],
            weight_decay=configuration["optimizer"]["weight_decay"],
        )

        train_loop(model, optimizer, criterion, scheduler, args.mode)

    elif args.mode == "test":
        checkpoint = load_checkpoint()

        if checkpoint is not None:
            start_epoch = checkpoint["epoch"]
            best_loss = checkpoint["best_loss"]
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
        finaly_test(loader=loader_test, model=model, criterion=criterion)
