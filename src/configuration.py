import torch

from type.type import ConfigurationType

configuration: ConfigurationType = {
    "last_epoch": 50,
    "seed": 42,
    "model_config": {
        "num_classes": 6,
        "dropout": 0.5,
    },
    "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "input_size": [128, 128],
    "optimizer": {"learning_rate": 1e-3, "weight_decay": 1e-4},
    "train_config": {
        "grad_norm_max": 0.5,
    },
    "target_list": [
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash",
    ],
}

get_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator_cpu = torch.Generator(device="cpu").manual_seed(configuration["seed"])
generator_gpu = torch.Generator(device=get_device).manual_seed(configuration["seed"])
