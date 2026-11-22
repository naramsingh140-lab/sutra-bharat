"""Adversarial Audit Module 2: Autograd Gradients, SelfAttention, Tensor Ops, Media & Edge Cases."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra import ai_engine as ai
from sutra import media_engine as media
from sutra import stdlib_extra as std


class TestAuditAI(unittest.TestCase):
    def test_01_tensor_rtruediv_and_scalar_ops(self):
        x = ai.Tensor([2.0, 4.0], requires_grad=True)
        y = 8.0 / x
        y.sum().backward()
        np.testing.assert_allclose(y.data, [4.0, 2.0])
        np.testing.assert_allclose(x.grad, [-2.0, -0.5])

    def test_02_self_attention_gradients_reach_all_projections(self):
        np.random.seed(1)
        sa = ai.SelfAttention(4)
        x = ai.Tensor(np.random.randn(3, 4), requires_grad=True)
        out = sa.forward(x)
        loss = (out ** 2).sum()
        loss.backward()
        # Every projection (Q, K, V, Out) AND input x MUST have non-zero gradients!
        self.assertGreater(np.abs(sa.q_proj.W.grad).sum(), 1e-6, "q_proj.W.grad is zero!")
        self.assertGreater(np.abs(sa.k_proj.W.grad).sum(), 1e-6, "k_proj.W.grad is zero! (detached!)")
        self.assertGreater(np.abs(sa.v_proj.W.grad).sum(), 1e-6, "v_proj.W.grad is zero!")
        self.assertGreater(np.abs(sa.out_proj.W.grad).sum(), 1e-6, "out_proj.W.grad is zero!")
        self.assertGreater(np.abs(x.grad).sum(), 1e-6, "x.grad is zero!")

    def test_03_conv2d_numerical_gradient_check(self):
        np.random.seed(2)
        conv = ai.Conv2d(2, 3, kernel_size=3, stride=1, padding=1)
        x = ai.Tensor(np.random.randn(1, 2, 4, 4), requires_grad=True)
        out = conv.forward(x)
        loss = (out ** 2).sum()
        loss.backward()

        # Finite-difference check on one weight element
        eps = 1e-5
        orig = conv.W.data[0, 0, 0, 0]
        conv.W.data[0, 0, 0, 0] = orig + eps
        l_plus = ((conv.forward(x).data) ** 2).sum()
        conv.W.data[0, 0, 0, 0] = orig - eps
        l_minus = ((conv.forward(x).data) ** 2).sum()
        conv.W.data[0, 0, 0, 0] = orig
        num_grad = (l_plus - l_minus) / (2 * eps)
        self.assertAlmostEqual(conv.W.grad[0, 0, 0, 0], num_grad, places=4)

    def test_04_small_dataset_split_never_empty(self):
        X = ai.Tensor([[1.0], [2.0]])
        y = ai.Tensor([[2.0], [4.0]])
        sp = ai.banto(X, y, test_size=0.2, seed=42)
        self.assertGreater(sp["X_train"].shape[0], 0)
        self.assertGreater(sp["X_test"].shape[0], 0)

    def test_05_photo_badlo_transforms(self):
        g = media.graphic_banao(16, 16, pattern="gradient")
        flipped = media.photo_badlo(g, size=[8, 8], gray=True, flip_h=True)
        self.assertEqual(flipped.shape, (1, 3, 8, 8))

    def test_06_web_server_bad_input_returns_clean_400(self):
        model = ai.Sequential([ai.Linear(2, 1)])
        srv = std.model_api_banao(model, port=0)
        try:
            import urllib.request, urllib.error
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}",
                data=b"not-valid-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
