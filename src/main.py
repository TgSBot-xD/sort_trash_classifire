import torch
from torch import nn

from configuration import configuration
from initial_spec import initial_spec_project
from loader import loader_test
from model import ModelCNN
from parse_data import parse_args
from train_model.train import test_work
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
    print(args)

    initial_spec_project()

    if args.test:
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
        train_loop(model, optimizer, criterion, scheduler)

    elif args.mode == "predict":
        pass

    # finaly_test(loader=loader_test, model=model, criterion=criterion)
