import importlib.util
import math
import unittest

import torch

from backend.attention import backend, dispatch, grouped


class AttentionTests(unittest.TestCase):
    def test_default_preserves_native(self):
        self.assertEqual(dispatch(lambda *args: 123)(None, None, None, None, 1), 123)
        self.assertEqual(backend.get(), "Default")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gqa_and_sinks(self):
        torch.manual_seed(42)
        for n in (1024, 1025):
            q, k, v = [torch.randn(n + 7, h, 128, device="cuda", dtype=torch.bfloat16)
                       for h in (16, 2, 2)]
            sinks = torch.linspace(-1, 13, 16, device="cuda")
            # Independent dense reference with an explicit extra softmax column.
            x, keys, values = (t[:n].float().transpose(0, 1) for t in (q, k, v))
            scores = x @ keys.repeat_interleave(8, 0).transpose(1, 2) / math.sqrt(128)
            prob = torch.cat((scores, sinks[:, None, None].expand(-1, n, 1)), -1).softmax(-1)
            ref = (prob[:, :, :-1] @ values.repeat_interleave(8, 0)).transpose(0, 1)
            for mode, tol in [("Flash H8", .008), ("SageAttention", .07), ("Sol Sparse", .04)]:
                with self.subTest(n=n, mode=mode):
                    if mode == "SageAttention" and importlib.util.find_spec("sageattention") is None:
                        self.skipTest("sageattention not installed")
                    y = grouped(q, k, v, sinks, n, mode)
                    self.assertFalse(y[n:].any())
                    self.assertLess(float((y[:n].float() - ref).norm() / ref.norm()), tol)


if __name__ == "__main__":
    unittest.main()
