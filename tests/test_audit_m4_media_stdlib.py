"""Audit Module 4: Media (Vision, Video, Audio) & Stdlib (Chart, File, Bhasha, Web) Edge Cases."""

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sutra import ai_engine as ai
from sutra import media_engine as media
from sutra import stdlib_extra as std


class TestAuditM4MediaStdlib(unittest.TestCase):
    def test_01_graphic_banao_unknown_pattern_raises_clear_error(self):
        with self.assertRaises(ValueError):
            media.graphic_banao(16, 16, pattern="invalid_pattern_xyz")

    def test_02_video_single_frame_grayscale_and_odd_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            vp = os.path.join(tmp, "gray.mp4")
            frames = ai.Tensor(np.random.rand(1, 1, 15, 17))
            media.frames_se_video(frames, vp, fps=2)
            out = media.video_se_frames(vp, max_frames=2)
            self.assertEqual(out.shape[0], 1)

    def test_03_short_audio_spectrogram_and_empty_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            ap = os.path.join(tmp, "short.wav")
            std.awaz_banao(ap, duration=0.01, sample_rate=8000)  # only 80 samples < 256 frame_size
            info = std.awaz_lo(ap)
            spec = std.spectrogram(info)
            self.assertEqual(spec.shape[0], 1)

            cp = os.path.join(tmp, "empty_loss.png")
            with self.assertRaises(ValueError):
                std.loss_graph([], out_path=cp)

    def test_04_json_likho_with_tensor_and_numpy(self):
        with tempfile.TemporaryDirectory() as tmp:
            jp = os.path.join(tmp, "t.json")
            t = ai.Tensor([[1.0, 2.0]])
            std.json_likho(jp, {"weights": t, "arr": np.array([3, 4])})
            loaded = std.json_padho(jp)
            self.assertEqual(loaded["weights"], [[1.0, 2.0]])
            self.assertEqual(loaded["arr"], [3, 4])

    def test_05_bhasha_sentiment_and_vocab_edge_cases(self):
        res = std.sentiment("!!! 12345 ???")
        self.assertEqual(res["label"], "Neutral (Samanya)")
        vocab = std.vocab_banao([])
        t = std.text_se_tensor(["hello"], vocab)
        self.assertEqual(t.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
