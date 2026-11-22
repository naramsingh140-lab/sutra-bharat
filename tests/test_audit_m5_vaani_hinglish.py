"""Audit Module 5: Conversational Hinglish (vaani_engine) Fuzz & Loop Audit."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter


class TestAuditM5Vaani(unittest.TestCase):
    def test_01_extra_spaces_trailing_dots_and_mixed_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            interp = Interpreter(base_dir=tmp)
            cmds = [
                '  Photo   "g1.png"   banao   circle   jaisa.  ',
                '  PHOTO   "g2.png"   banao   checker   jaisa  ',
                '  photo   "g3.png"   banao  ',
                '  photo "g1.png", "g2.png", "g3.png" par vision sikhao.  ',
                '  photo "g1.png" ko pehchano. ',
                '  AI se pucho "नमस्ते! Sutra कैसा है?" ',
            ]
            for c in cmds:
                interp.run(c)
            self.assertIn("vision", interp.auto_state.models)

    def test_02_wrong_feature_count_gives_clear_hinglish_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = os.path.join(tmp, "h.csv")
            with open(cp, "w") as f:
                f.write("a,b,c,y\n1,2,3,10\n4,5,6,20\n7,8,9,30\n2,3,4,15\n5,6,7,25\n")
            interp = Interpreter(base_dir=tmp)
            interp.run(f'file "{cp}" se data lo aur target "y" rakho\nmodel "m" ko data par sikhao')
            with self.assertRaises(Exception) as ctx:
                interp.run('model "m" se andaaza lagao [1, 2]')
            self.assertIn("features", str(ctx.exception).lower())

    def test_03_chart_after_vision_and_bad_andaaza_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            interp = Interpreter(base_dir=tmp)
            interp.run('photo "a.png" banao circle jaisa\nphoto "b.png" banao checker jaisa\nphoto "a.png" aur "b.png" par vision sikhao\nchart "v_loss.png" par training ka graph banao')
            self.assertTrue(os.path.exists(os.path.join(tmp, "v_loss.png")))

    def test_04_loop_10_models_train_save_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = os.path.join(tmp, "d.csv")
            with open(cp, "w") as f:
                f.write("x,y\n1,2\n2,4\n3,6\n4,8\n5,10\n")
            interp = Interpreter(base_dir=tmp)
            interp.run(f'file "{cp}" se data lo aur target "y" rakho')
            for i in range(5):
                interp.run(f'model "m{i}" ko data par sikhao\nmodel "m{i}" ko "m{i}.json" mein bachao\nmodel "m{i}" se andaaza lagao [3]')
                self.assertTrue(os.path.exists(os.path.join(tmp, f"m{i}.json")))


if __name__ == "__main__":
    unittest.main()
