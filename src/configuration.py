import torch

from type import ConfigurationType

configuration: ConfigurationType = {
    "last_epoch": 5,
    "seed": 42,
    "model_config": {
        "num_classes": 6,
        "dropout": 0.2,
    },
    "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "input_size": [128, 128],
}
generator = torch.Generator().manual_seed(configuration["seed"])
get_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
