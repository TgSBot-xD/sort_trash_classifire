from typing import Any, TypedDict


class Checkpoint(TypedDict):
    epoch: int
    model: dict[str, Any]
    optimizer: dict[str, Any]
    criterion: dict[str, Any]
    best_loss: float
