"""Pure-Python schedules shared by MatRank training and protocol tests."""


def unlabeled_loss_weight(
    epoch,
    *,
    initial=0.10,
    maximum=0.38,
    warmup_epochs=6.0,
):
    """Linearly warm the unlabeled weight from ``initial`` to ``maximum``."""
    if maximum < initial:
        raise ValueError("maximum must be greater than or equal to initial")
    if warmup_epochs <= 0:
        raise ValueError("warmup_epochs must be positive")
    if epoch is None:
        return float(initial)

    progress = min(max(float(epoch), 0.0) / float(warmup_epochs), 1.0)
    return float(initial) + (float(maximum) - float(initial)) * progress
