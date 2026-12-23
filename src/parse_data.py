import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI для запуска модели")

    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "predict", "test", "transfer_learning"],
        required=True,
        help="Режим работы модели",
    )

    parser.add_argument(
        "--test-train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Режим работы модели",
    )

    return parser.parse_args()
