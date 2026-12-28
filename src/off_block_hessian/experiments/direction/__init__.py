"""Compare residual corrections on construction and disjoint transfer batches."""


def require(condition: bool, message: str) -> None:
    """Reject an invalid input or measurement receipt."""
    if not condition:
        raise ValueError(message)
