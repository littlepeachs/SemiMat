import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "compute_test_mae.py"
)
SPEC = importlib.util.spec_from_file_location("compute_test_mae", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TestMaeAlignment(unittest.TestCase):
    def test_matching_duplicate_ids_use_position(self):
        pred_ids = np.array(["7", "7", "9"])
        target_ids = np.array(["7", "7", "9"])
        targets = np.array([1.0, 4.0, 8.0])
        aligned, mode = MODULE.align_targets(pred_ids, target_ids, targets)
        np.testing.assert_array_equal(aligned, targets)
        self.assertEqual(mode, "position")

    def test_reordered_unique_ids_use_id_alignment(self):
        pred_ids = np.array(["b", "a"])
        target_ids = np.array(["a", "b"])
        targets = np.array([1.0, 2.0])
        aligned, mode = MODULE.align_targets(pred_ids, target_ids, targets)
        np.testing.assert_array_equal(aligned, np.array([2.0, 1.0]))
        self.assertEqual(mode, "id")

    def test_reordered_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            MODULE.align_targets(
                np.array(["7", "9", "7"]),
                np.array(["7", "7", "9"]),
                np.array([1.0, 4.0, 8.0]),
            )


if __name__ == "__main__":
    unittest.main()
