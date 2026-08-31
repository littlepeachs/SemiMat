import sys
import unittest

from models.encoders import get_encoder_class


class TestLazyEncoders(unittest.TestCase):
    def test_schnet_does_not_import_optional_m3gnet_stack(self):
        encoder = get_encoder_class("schnet")
        self.assertEqual(encoder.__name__, "SchNetEncoder")
        self.assertNotIn("dgl", sys.modules)
        self.assertNotIn("matgl", sys.modules)


if __name__ == "__main__":
    unittest.main()
