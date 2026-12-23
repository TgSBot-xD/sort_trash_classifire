from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models import mobilenet_v2

from configuration import configuration, get_device
from dataset import loader_test, loader_train
from initial_spec import initial_spec_project
from model import ModelCNN, load_checkpoint
from parse_data import parse_args
from train_model.train import finaly_test, mode_prediction, test_work
from train_model.work_loop import train_loop

model = ModelCNN(
    num_classes=configuration["model_config"]["num_classes"],
    dropout=configuration["model_config"]["dropout"],
)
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

    checkpoint = load_checkpoint()

    if checkpoint is not None and not args.test_train:
        model.load_state_dict(checkpoint["model"])

    initial_spec_project()

    if args.test_train:
        features, labels = next(iter(loader_train))
        test_work(
            X=features,
            y=labels,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            epochs=20,
        )

    if args.mode == "train" and not args.test_train:
        train_loop(model, optimizer, criterion, scheduler, mode=args.mode)

    elif args.mode == "predict" and not args.test_train:
        mode_prediction(Path("./photo.jpg"), model)

    elif args.mode == "transfer_learning" and not args.test_train:
        model = mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
        model.to(device=get_device)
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

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=configuration["last_epoch"], eta_min=1e-6
        )

        train_loop(model, optimizer, criterion, scheduler, args.mode)

    elif args.mode == "test" and not args.test_train:
        # model = torchvision.models.mobilenet_v2(weights=None)
        # model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)
        # checkpoint = load_checkpoint(Path("./transfer_model.pt"))
        # if checkpoint is not None:
        #     model.load_state_dict(checkpoint["model"])
        finaly_test(loader=loader_test, model=model, criterion=criterion)
