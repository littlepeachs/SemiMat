import ast
import unittest
from pathlib import Path


BASELINES = {
    "supervised",
    "pimodel",
    "meanteacher",
    "mixmatch",
    "rda",
    "clss",
}


class TestBaselineSurface(unittest.TestCase):
    def test_every_baseline_has_a_loss_route(self):
        path = Path(__file__).resolve().parents[1] / "trainer" / "property_trainer.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        routes = set()
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "loss_fn_dict"
                for target in node.targets
            ):
                continue
            routes = {
                key.value
                for key in node.value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
        self.assertTrue(BASELINES.issubset(routes))

    def test_no_debugger_or_development_method_names(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "models" / "baselines.py").read_text(encoding="utf-8")
        self.assertNotIn("pdb" + ".set_trace", source)
        self.assertNotIn("Rank" + "Up", source)


if __name__ == "__main__":
    unittest.main()
