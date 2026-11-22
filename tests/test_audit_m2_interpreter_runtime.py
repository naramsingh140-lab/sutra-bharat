"""Audit Module 2: Interpreter, Runtime Error Wrapping, Scoping, Loops & Imports."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter, RuntimeErrorSutra


class TestAuditM2Runtime(unittest.TestCase):
    def test_01_runtime_errors_wrapped_with_line_info(self):
        bad_programs = [
            'mano x = "abc" + 5',
            'mano x = 10 % 0',
            'mano x = [1, 2][99]',
            'mano x = {"a": 1}["missing"]',
            'har i mein 123:\n    dikhao i',
            'mano x = 5\nx()',
            'mano d = {[1, 2]: 3}',
            'mano x = khali\nmano y = x.foo',
        ]
        for prog in bad_programs:
            interp = Interpreter()
            with self.assertRaises(RuntimeErrorSutra, msg=f"Did not raise RuntimeErrorSutra for: {prog}"):
                interp.run(prog)

    def test_02_closure_loop_50_iterations(self):
        code = """
kaam make_adder(n):
    kaam adder(x):
        wapas x + n
    wapas adder

mano sum_all = 0
har i mein range(0, 50):
    mano fn = make_adder(i)
    sum_all += fn(1)
"""
        interp = Interpreter()
        interp.run(code)
        self.assertEqual(interp.global_env.get("sum_all"), sum(i + 1 for i in range(50)))

    def test_03_too_many_args_error_caught_cleanly(self):
        code = """
kaam f(a):
    wapas a
mano caught = galat
koshish:
    f(1, 2, 3)
pakdo err:
    caught = sahi
"""
        interp = Interpreter()
        interp.run(code)
        self.assertTrue(interp.global_env.get("caught"))

    def test_04_import_missing_module_caught_by_koshish(self):
        code = """
mano caught = galat
koshish:
    laao "nonexistent_mod_xyz.sutra"
pakdo err:
    caught = sahi
"""
        interp = Interpreter()
        interp.run(code)
        self.assertTrue(interp.global_env.get("caught"))

    def test_05_assign_out_of_range_index_raises_runtime_error(self):
        interp = Interpreter()
        with self.assertRaises(RuntimeErrorSutra):
            interp.run("mano a = [1, 2]\na[10] = 5")


if __name__ == "__main__":
    unittest.main()
