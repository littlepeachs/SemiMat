"""Evaluation-protocol guards with no machine-learning dependencies."""


def should_load_test(mode):
    """The test split is available only in the explicit reporting process."""
    return mode == "predict_test"


def assert_training_is_test_free(mode, test_loader):
    if mode == "train" and test_loader is not None:
        raise RuntimeError(
            "Protocol violation: the test split must not be loaded during training"
        )
