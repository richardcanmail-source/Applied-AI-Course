"""CLI entry point to train and persist the Iris model.

Run with:  python -m applied_ai.train
"""

from __future__ import annotations

from applied_ai.model import train


def main() -> None:
    result = train()
    print(
        "Trained Iris model "
        f"(train={result.n_train}, test={result.n_test}, "
        f"accuracy={result.accuracy:.3f})"
    )
    print(f"Saved model artifact to {result.model_path}")


if __name__ == "__main__":
    main()
