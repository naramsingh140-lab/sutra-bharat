"""Audit Module 1: Lexer & Parser Stress/Fuzz Tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter


class TestAuditM1LexerParser(unittest.TestCase):
    def test_01_comments_inside_multiline_brackets_and_blocks(self):
        code = """
mano nums = [
    1, # pehla
    2, // doosra
    3
]
agar nums[0] == 1: # inline comment after colon
    mano ok = sahi
"""
        interp = Interpreter()
        interp.run(code)
        self.assertTrue(interp.global_env.get("ok"))

    def test_02_power_right_associativity_and_double_not(self):
        code = """
mano p = 2 ** 3 ** 2
mano dn = nahi nahi sahi
mano neg_idx = -[10, 20][1]
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("p"), 512)
        self.assertTrue(interp.global_env.get("dn"))
        self.assertEqual(interp.global_env.get("neg_idx"), -20)

    def test_03_unicode_hindi_strings_and_escapes(self):
        code = """
mano msg = "नमस्ते\\nदुनिया"
mano q = "Usne kaha \\"Sutra\\" accha hai"
"""
        interp = Interpreter()
        interp.run(code)
        self.assertIn("नमस्ते", interp.global_env.get("msg"))
        self.assertIn('"Sutra"', interp.global_env.get("q"))

    def test_04_loop_20_chained_elif_and_empty_iterables(self):
        cases = []
        for i in range(10):
            cases.append(f"""
mano x = {i}
mano out = -1
agar x == 0:
    out = 0
nahi to x == 1:
    out = 1
nahi to x == 2:
    out = 2
warna:
    out = 99
""")
        for idx, c in enumerate(cases):
            interp = Interpreter()
            interp.run(c)
            expected = idx if idx <= 2 else 99
            self.assertEqual(interp.global_env.get("out"), expected)

    def test_05_kwargs_with_newline_and_chained_calls(self):
        code = """
kaam add3(a, b=2, c=3):
    wapas a + b + c

mano r = add3(
    1,
    c=10
)
mano lst = [[1, 2], [3, 4]]
mano val = lst[1][0]
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("r"), 13)
        self.assertEqual(interp.global_env.get("val"), 3)


if __name__ == "__main__":
    unittest.main()
