from typing import Any, TypedDict


class ModelConfigType(TypedDict):
    num_classes: int
    dropout: float


class NormalizeType(TypedDict):
    mean: list[float]
    std: list[float]


class CheckpointType(TypedDict):
    architecture: str
    model_config: ModelConfigType
    model: dict[str, Any]
    class_names: list[str]
    input_size: list[int]
    normalize: NormalizeType

    epoch: int
    best_loss: float
    optimizer: dict[str, Any]


class OptimizerType(TypedDict):
    learning_rate: float
    weight_decay: float


class TrainConfigType(TypedDict):
    grad_norm_max: float


class TestTrainType(TypedDict):
    check_status: bool
    last_epoch: int


class ConfigurationType(TypedDict):
    last_epoch: int
    seed: int
    model_config: ModelConfigType
    normalize: NormalizeType
    input_size: list[int]
    optimizer: OptimizerType
    train_config: TrainConfigType
    target_list: list[str]


if __name__ == "__main__":
    pass
