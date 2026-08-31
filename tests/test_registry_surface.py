import ast
import unittest
from pathlib import Path


EXPECTED = {
    "supervised",
    "pimodel",
    "meanteacher",
    "mixmatch",
    "rda",
    "clss",
    "matrank",
    "matrank_abl_no_anchor",
    "matrank_abl_no_cross_rank",
    "matrank_abl_no_smooth",
    "matrank_abl_no_lbl_rank",
}


class TestRegistrySurface(unittest.TestCase):
    def test_exact_public_model_registry(self):
        names = set()
        model_dir = Path(__file__).resolve().parents[1] / "models"
        for path in model_dir.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                function = node.func
                if (
                    isinstance(function, ast.Attribute)
                    and function.attr == "register_model"
                    and isinstance(node.args[0], ast.Constant)
                ):
                    names.add(node.args[0].value)
        self.assertEqual(names, EXPECTED)

if __name__ == "__main__":
    unittest.main()
