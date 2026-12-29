import unittest

import torch

from backend import w4a8_ops as ops

HAS_TRITON = ops.triton is not None and torch.cuda.is_available()


class W4A8KernelTests(unittest.TestCase):
    def test_tile_table_indexed(self):
        cpu = torch.device("cpu")
        table, bm = ops._build_tile_table_indexed([(2, 100), (5, 3)], cpu)
        self.assertEqual(bm, 64)
        self.assertEqual(table.tolist(), [[0, 100, 2], [64, 100, 2], [100, 103, 5]])
        table, bm = ops._build_tile_table([0, 40, 0, 5], cpu)
        self.assertEqual(bm, 32)
        self.assertEqual(table.tolist(), [[0, 40, 1], [32, 40, 1], [40, 45, 3]])

    @unittest.skipUnless(HAS_TRITON, "CUDA and Triton required")
    def test_grouped_mm_with_indexed_tiles(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        w = torch.randn(6, 128, 256, device=dev, dtype=torch.bfloat16)
        x = torch.randn(103, 256, device=dev, dtype=torch.bfloat16)
        table, bm = ops._build_tile_table_indexed([(2, 100), (5, 3)], dev)
        got = ops._grouped_mm_triton(x, w, table, bm).float()
        want = torch.cat([x[:100].float() @ w[2].float().T, x[100:].float() @ w[5].float().T])
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(HAS_TRITON, "CUDA and Triton required")
    def test_quip_e8p_unpack(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        for k_oct in (32, 96):  # 96 leaves a partial final block
            idx = torch.randint(0, 256, (3, 5, k_oct), dtype=torch.uint8, device=dev)
            signs = torch.randint(0, 256, (3, 5, k_oct), dtype=torch.uint8, device=dev)
            sr = torch.rand(3, 5, k_oct // 8, device=dev)
            sc = torch.rand(3, 5, device=dev)
            cb = torch.randn(256, 8, device=dev)
            got = ops._unpack_quip_e8p_rotated_triton(idx, signs, sr, sc, cb, group_size=64)
            neg = ((signs[..., None].int() >> torch.arange(8, device=dev)) & 1).bool()
            vals = cb[idx.long()]
            scale = (sr * sc[..., None]).repeat_interleave(64, dim=-1)
            want = torch.where(neg, -vals, vals).flatten(-2) * scale
            torch.testing.assert_close(got, want.to(torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
