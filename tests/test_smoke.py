import unittest
from pathlib import Path

import torch

from model import MNISTModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ModelSmokeTests(unittest.TestCase):
    def test_forward_shape(self):
        model = MNISTModel()
        output = model(torch.rand(4, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (4, 10))
        self.assertTrue(torch.isfinite(output).all())

    def test_pretrained_checkpoint_loads(self):
        checkpoint = PROJECT_ROOT / "models" / "mnist_model.pth"
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = MNISTModel()
        model.load_state_dict(state_dict)

    def test_parameter_count(self):
        model = MNISTModel()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 109386)


if __name__ == "__main__":
    unittest.main()
