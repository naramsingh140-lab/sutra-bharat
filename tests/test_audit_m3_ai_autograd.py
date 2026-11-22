"""Audit Module 3: AI/ML Engine, Autograd, Layers, Losses, Save/Load & CSV Edge Cases."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra import ai_engine as ai


class TestAuditM3AI(unittest.TestCase):
    def test_01_tensor_exp_scalar_and_double_backward(self):
        x = ai.Tensor([0.0, 1.0], requires_grad=True)
        y = x.exp()
        y.sum().backward()
        np.testing.assert_allclose(y.data, [1.0, np.e])
        np.testing.assert_allclose(x.grad, [1.0, np.e])

        # Scalar tensor item & backward
        s = ai.Tensor(3.0, requires_grad=True)
        z = s * s
        z.backward()
        self.assertEqual(s.grad.item(), 6.0)

    def test_02_self_attention_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "attn.json")
            m = ai.Sequential([ai.SelfAttention(4), ai.Linear(4, 2)])
            ai.model_bachao(m, p)
            m2 = ai.model_uthao(p)
            x = ai.Tensor(np.random.randn(3, 4))
            np.testing.assert_allclose(m.forward(x).data, m2.forward(x).data, atol=1e-6)

    def test_03_linear_1d_input_and_cross_entropy_1d_targets(self):
        lin = ai.Linear(3, 2)
        x1d = ai.Tensor([1.0, 2.0, 3.0], requires_grad=True)
        out = lin.forward(x1d)
        self.assertEqual(out.shape, (1, 2))

        logits = ai.Tensor([[2.0, 0.5], [0.1, 3.0]], requires_grad=True)
        y_idx = ai.Tensor([0, 1])  # 1D class indices instead of one-hot
        loss = ai.cross_entropy_loss(logits, y_idx)
        loss.backward()
        self.assertGreater(np.abs(logits.grad).sum(), 0.0)

    def test_04_csv_with_missing_or_empty_rows_and_constant_normalize(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = os.path.join(tmp, "messy.csv")
            with open(cp, "w", encoding="utf-8") as f:
                f.write("a,b,target\n1,5,10\n\n1,5,20\n1,,30\n1,5,40\n")
            ds = ai.csv_xy(cp, target="target")
            self.assertGreaterEqual(ds["X"].shape[0], 3)
            norm = ai.normalize(ds["X"])
            self.assertFalse(np.isnan(norm["data"].data).any())

    def test_05_train_karo_with_batch_size_loop(self):
        np.random.seed(0)
        X = ai.Tensor(np.random.randn(40, 3))
        y = ai.Tensor(np.random.randn(40, 1))
        m = ai.Sequential([ai.Linear(3, 8), ai.ReLU(), ai.Linear(8, 1)])
        res = ai.train_karo(m, X, y, epochs=20, batch_size=10, verbose=False)
        self.assertEqual(len(res["history"]), 20)


if __name__ == "__main__":
    unittest.main()
