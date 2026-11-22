"""Adversarial Audit Module 1: Core Language, Lexer, Parser, Scoping, Paths & Conversational Hinglish."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter, RuntimeErrorSutra


class TestAuditCore(unittest.TestCase):
    def test_01_multiline_brackets_inside_indented_block(self):
        code = """
kaam banao_list():
    mano items = [
        10,
        20,
        30
    ]
    wapas items

mano res = banao_list()
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("res"), [10, 20, 30])

    def test_02_nested_loops_break_continue_and_return_in_try(self):
        code = """
mano total = 0
har i mein range(0, 4):
    har j mein range(0, 4):
        agar j == 1:
            aage
        agar j == 3:
            roko
        total += 1

kaam safe_div(a, b):
    koshish:
        wapas a / b
    pakdo err:
        wapas -1

mano r1 = safe_div(10, 2)
mano r2 = safe_div(10, 0)
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("total"), 8)
        self.assertEqual(interp.global_env.get("r1"), 5.0)
        self.assertEqual(interp.global_env.get("r2"), -1)

    def test_03_relative_paths_for_ai_vision_video_from_different_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = os.path.join(tmp, "data.csv")
            with open(csv_p, "w", encoding="utf-8") as f:
                f.write("x,y\n1,2\n2,4\n3,6\n4,8\n5,10\n")

            script_p = os.path.join(tmp, "run.sutra")
            interp = Interpreter(base_dir=tmp)
            code = """
laao "ai"
laao "vision"
laao "video"
laao "data"

mano d = data.csv_xy("data.csv", "y")
mano g = vision.graphic_banao(16, 16, pattern="circle")
vision.photo_bachao(g, "img.png")
mano loaded = vision.photo_lo("img.png")
video.frames_se_video(loaded, "v.mp4", fps=2)
mano vf = video.video_se_frames("v.mp4", max_frames=1, size=[16, 16])
"""
            interp.run(code, filename=script_p)
            self.assertTrue(os.path.exists(os.path.join(tmp, "img.png")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "v.mp4")))

    def test_04_negative_indexing_and_dict_access(self):
        code = """
mano lst = [10, 20, 30]
mano last = lst[-1]
mano d = {"naam": "Sutra", "ank": 3}
mano n = d["naam"]
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("last"), 30)
        self.assertEqual(interp.global_env.get("n"), "Sutra")

    def test_05_hinglish_single_quotes_and_extra_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            interp = Interpreter(base_dir=tmp)
            code = """
  photo 'g1.png' banao circle jaisa
  photo 'g2.png' banao checker jaisa
  photo 'g1.png' aur 'g2.png' par vision sikhao
  photo 'g1.png' ko pehchano
"""
            interp.run(code)
            self.assertIn("vision", interp.auto_state.models)


if __name__ == "__main__":
    unittest.main()
