"""Deep v4 Regression Audit: Verifies all 22+ edge cases, resource safety, and math/parser fixes."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter, RuntimeErrorSutra
from sutra import ai_engine as ai
from sutra import media_engine as media


class TestAuditV4Deep(unittest.TestCase):
    def test_01_lexer_floats_sci_and_parser_trailing_commas_slicing_chained_cmp(self):
        code = """
mano a = .5
mano b = 1e-3
mano c = 2.5E+2
mano l = [10, 20, 30, 40,]
mano sl = l[1:3]
mano sl2 = l[:2]
mano d = {"x": 1, "y": 2,}
mano ch1 = 1 < 2 < 3
mano ch2 = 1 < 3 < 2
"""
        it = Interpreter()
        it.run(code)
        self.assertEqual(it.global_env.get("a"), 0.5)
        self.assertEqual(it.global_env.get("b"), 0.001)
        self.assertEqual(it.global_env.get("c"), 250.0)
        self.assertEqual(it.global_env.get("sl"), [20, 30])
        self.assertEqual(it.global_env.get("sl2"), [10, 20])
        self.assertEqual(it.global_env.get("d"), {"x": 1, "y": 2})
        self.assertTrue(it.global_env.get("ch1"))
        self.assertFalse(it.global_env.get("ch2"))

    def test_02_circular_import_raises_runtime_error_not_recursion(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "a.sutra"), "w") as f: f.write('laao "b.sutra"\nmano x = 1')
            with open(os.path.join(tmp, "b.sutra"), "w") as f: f.write('laao "a.sutra"\nmano y = 2')
            with self.assertRaises(RuntimeErrorSutra):
                Interpreter(base_dir=tmp).run('laao "a.sutra"')

    def test_03_ai_3d_self_attention_pow_zero_div_zero_and_empty_checks(self):
        sa = ai.SelfAttention(4)
        x3d = ai.Tensor(np.random.randn(2, 5, 4), requires_grad=True)
        out = sa.forward(x3d)
        out.sum().backward()
        self.assertEqual(out.shape, (2, 5, 4))
        self.assertGreater(np.abs(sa.k_proj.W.grad).sum(), 0.0)

        xp = ai.Tensor([0.0, 2.0], requires_grad=True)
        yp = xp ** 0.5
        yp.sum().backward()
        self.assertTrue(np.isfinite(xp.grad).all())

        with self.assertRaises(ZeroDivisionError):
            _ = 1.0 / ai.Tensor([0.0, 2.0])
        with self.assertRaises(ValueError):
            ai.Tensor([]).mean()
        with self.assertRaises(ValueError):
            ai.Conv2d(3, 4, kernel_size=5, padding=0).forward(ai.Tensor(np.zeros((1, 3, 2, 2))))
        with self.assertRaises(ValueError):
            ai.MaxPool2d(4, 4).forward(ai.Tensor(np.zeros((1, 3, 2, 2))))
        with self.assertRaises(ValueError):
            ai.sachai([], [])
        with self.assertRaises(ValueError):
            ai.banto([[1, 2]], [[1]])
        with self.assertRaises(ValueError):
            ai.normalize([])

    def test_04_media_and_vaani_clean_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "neg.png")
            media.photo_bachao(ai.Tensor(np.full((1, 3, 8, 8), -0.5)), p)
            self.assertGreaterEqual(media.photo_lo(p).data.min(), 0.0)

            with self.assertRaises(ValueError):
                media.graphic_banao(0, 16, pattern="circle")
            with self.assertRaises(FileNotFoundError):
                media.video_se_frames(os.path.join(tmp, "missing.mp4"))

            cp = os.path.join(tmp, "h.csv")
            with open(cp, "w") as f: f.write("a,y\n1,2\n2,4\n3,6\n4,8\n5,10\n")
            it = Interpreter(base_dir=tmp)
            it.run(f'file "{cp}" se data lo aur target "y" rakho\nmodel "m" ko data par sikhao')
            with self.assertRaises(RuntimeErrorSutra) as ctx:
                it.run('model "m" se andaaza lagao ["abc"]')
            self.assertIn("sankhya", str(ctx.exception).lower())

            with self.assertRaises(RuntimeErrorSutra) as ctx2:
                it.run('photo "no1.png" aur "no2.png" par vision sikhao')
            self.assertIn("nahi mili", str(ctx2.exception).lower())


    def test_05_extreme_validations_and_stray_control_signals(self):
        from sutra.parser import ParserError
        from sutra import stdlib_extra as std
        from sutra import llm_engine as llm

        with self.assertRaises(RuntimeErrorSutra):
            Interpreter().run("wapas 5")
        with self.assertRaises(RuntimeErrorSutra):
            Interpreter().run("roko")
        with self.assertRaises(RuntimeErrorSutra):
            Interpreter().run("aage")
        with self.assertRaises(ParserError):
            Interpreter().run("kaam f(a, a):\n    wapas a")
        with self.assertRaises(ValueError):
            ai.Linear(0, 2)
        with self.assertRaises(ValueError):
            ai.Conv2d(3, 4, 3, stride=0)
        with self.assertRaises(ValueError):
            ai.MaxPool2d(2, stride=0)
        with self.assertRaises(ValueError):
            ai.train_karo(ai.Sequential([ai.Linear(2, 1)]), [[1, 2], [3, 4]], [[1]], epochs=2, verbose=False)
        with self.assertRaises(ValueError):
            ai.train_karo(ai.Sequential([ai.Linear(2, 1)]), [[1, 2]], [[1]], epochs=0, verbose=False)
        with self.assertRaises(ValueError):
            media.frames_se_video(ai.Tensor(np.zeros((0, 3, 8, 8))), "/tmp/x.mp4")
        with self.assertRaises(ValueError):
            std.awaz_banao("/tmp/x.wav", duration=0)
        with self.assertRaises(ValueError):
            std.bar_chart(["a", "b"], [1], "/tmp/b.png")
        with self.assertRaises(ValueError):
            std.line_chart([1, 2], [1], "/tmp/l.png")
        res = llm.AIAgent("A", "R", {"t": lambda x: 1 / 0}).run("use t")
        self.assertIn("Tool Error", res["tool_outputs"]["t"])

if __name__ == "__main__":
    unittest.main()
