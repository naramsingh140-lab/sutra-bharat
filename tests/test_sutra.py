"""Comprehensive Unit, Integration, and Error-Hunting Tests for Sutra v3."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra.interpreter import Interpreter


class TestSutraV3(unittest.TestCase):
    def setUp(self):
        self.interp = Interpreter()

    def test_indentation_and_clean_hinglish_syntax(self):
        code = """
mano kul = 0
har i mein range(1, 6):
    agar i % 2 == 0:
        kul += i
    nahi to i == 5:
        kul += 5
    warna:
        aage

kaam varg(n):
    wapas n * n

mano parinam = varg(kul)
"""
        self.interp.run(code)
        self.assertEqual(self.interp.global_env.get("kul"), 11)
        self.assertEqual(self.interp.global_env.get("parinam"), 121)

    def test_koshish_pakdo_error_handling_and_edge_cases(self):
        code = """
laao "file"
mano pakda_gaya = galat
mano msg = ""
koshish:
    mano txt = file.file_padho("ye_file_nahi_hai_12345.txt")
pakdo err:
    pakda_gaya = sahi
    msg = err

mano zero_err = galat
koshish:
    mano x = 10 / 0
pakdo e:
    zero_err = sahi
"""
        self.interp.run(code)
        self.assertTrue(self.interp.global_env.get("pakda_gaya"))
        self.assertTrue(self.interp.global_env.get("zero_err"))

    def test_all_six_mandatory_libraries_and_live_web_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "h.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("area,rooms,price\n500,1,20\n1000,2,40\n1500,3,60\n2000,4,80\n2500,5,100\n")

            interp = Interpreter(base_dir=tmp)
            code = f"""
laao "file"
laao "samay"
laao "chart"
laao "bhasha"
laao "awaz"
laao "web"

mano t0 = samay.timer_shuru()
aaj ki tareekh aur samay dikhao

file "{csv_path}" se data lo aur target "price" rakho
model "ghar" ko data par sikhao
chart "loss.png" par training ka graph banao

folder "." ki sabhi files dikhao
file.json_likho("meta.json", {{"naam": "Sutra", "version": 3}})
json "meta.json" padho

text "yeh product bahut accha aur badhiya hai" ka sentiment batao
mano vocab = bhasha.vocab_banao(["accha product", "kharab quality", ""])
mano text_t = bhasha.text_se_tensor(["accha product", "naya anjaan shabd"], vocab)
mano text_shape = text_t.shape

awaz "test.wav" banao
awaz "test.wav" se data nikalo

model "ghar" ko web par chalu karo
mano api_resp = web.web_bhejo("http://127.0.0.1:" + shabd(api_port), {{"input": [0.5, 0.5]}})
mano elapsed = samay.timer_band(t0)
"""
            # Note: 'shabd' is both module and builtin str; test 'str' alias or keep 'shabd' safe!
            # Wait: let's see what happens when `laao "bhasha"` overwrites `shabd`!
            # GREAT CATCH! Testing this right now will reveal if `laao "bhasha"` shadows `shabd(...)`!
            np.random.seed(42)
            try:
                interp.run(code)
            finally:
                for s in interp.auto_state.servers:
                    s.stop()

            self.assertTrue(os.path.exists(os.path.join(tmp, "loss.png")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "test.wav")))
            self.assertEqual(interp.global_env.get("json_data")["version"], 3)
            self.assertIn("prediction", interp.global_env.get("api_resp"))
            self.assertEqual(interp.global_env.get("text_shape")[0], 2)

    def test_batch_dataloader(self):
        code = """
laao "ai"
mano X = ai.tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
mano y = ai.tensor([[1], [0], [1], [0], [1]])
mano batches = ai.batch_banao(X, y, batch_size=2)
mano b_count = lambai(batches)
"""
        self.interp.run(code)
        self.assertEqual(self.interp.global_env.get("b_count"), 3)


if __name__ == "__main__":
    unittest.main()
