import unittest

from utils.matrank_schedule import unlabeled_loss_weight
from utils.protocol import assert_training_is_test_free, should_load_test


class TestProtocol(unittest.TestCase):
    def test_test_is_loaded_only_for_explicit_reporting(self):
        self.assertFalse(should_load_test("train"))
        self.assertFalse(should_load_test("predict_val"))
        self.assertTrue(should_load_test("predict_test"))

    def test_training_rejects_test_loader(self):
        with self.assertRaisesRegex(RuntimeError, "Protocol violation"):
            assert_training_is_test_free("train", object())
        assert_training_is_test_free("train", None)

    def test_unlabeled_weight_starts_at_reported_value(self):
        self.assertAlmostEqual(unlabeled_loss_weight(None), 0.10)
        self.assertAlmostEqual(unlabeled_loss_weight(0.0), 0.10)
        self.assertAlmostEqual(unlabeled_loss_weight(3.0), 0.24)
        self.assertAlmostEqual(unlabeled_loss_weight(6.0), 0.38)
        self.assertAlmostEqual(unlabeled_loss_weight(20.0), 0.38)


if __name__ == "__main__":
    unittest.main()
