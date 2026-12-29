"""Tests for Windows exact-pinned RAM helpers, per-step checkpoint/resume, and live preview."""

from __future__ import annotations

import gc
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def test_lazy_import_no_torch() -> None:
    code = (
        "import importlib.util, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT.parent)!r}); "
        f"pkg_name = {REPO_ROOT.name.replace('-', '_')!r}; "
        f"spec = importlib.util.spec_from_file_location(pkg_name, {str(REPO_ROOT / '__init__.py')!r}, submodule_search_locations=[{str(REPO_ROOT)!r}]); "
        "mod = importlib.util.module_from_spec(spec); sys.modules[pkg_name] = mod; spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'; "
        "print('lazy_import_ok', len(mod.NODE_CLASS_MAPPINGS))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "lazy_import_ok" in out
    print(f"[PASS] lazy import (torch loaded on import?: False, nodes={out.strip().split()[-1]})")


def test_exact_pinned_linux_and_win_structure() -> None:
    from backend.pread_safetensors import (
        AlignedPinnedBuffer,
        _WIN_MEM_COMMIT,
        _WIN_MEM_RELEASE,
        _WIN_MEM_RESERVE,
        _WIN_PAGE_READWRITE,
        _WinPinnedOwner,
        _load_win_pin_libs,
        alloc_exact_pinned,
    )

    assert _WIN_MEM_COMMIT == 0x1000
    assert _WIN_MEM_RESERVE == 0x2000
    assert _WIN_MEM_RELEASE == 0x8000
    assert _WIN_PAGE_READWRITE == 0x04
    assert _load_win_pin_libs() is None  # clean no-op on Linux
    assert _WinPinnedOwner is not None

    if torch.cuda.is_available():
        n_bytes = 20 * 1024 * 1024 + 123  # >= 16 MiB, non-power-of-2
        t = alloc_exact_pinned((n_bytes,), torch.uint8, pin_memory=True)
        assert t.shape == (n_bytes,)
        assert t.data_ptr() % 4096 == 0
        # Slice-safe GC test: dropping base view must not invalidate slice!
        s = t[4096 : 8192]
        s.fill_(7)
        del t
        gc.collect()
        assert int(s[0].item()) == 7 and int(s[-1].item()) == 7
        del s
        gc.collect()

        buf = AlignedPinnedBuffer(20 * 1024 * 1024, pin_memory=True)
        a = buf.ensure(20 * 1024 * 1024)
        assert a.data_ptr() % 4096 == 0
        buf.release()
    print("[PASS] exact pinned allocator (Linux alignment + GC slice-safe + Windows ctypes helpers)")


def test_euler_parity_and_checkpoint_resume_and_preview() -> None:
    from backend import pipeline as pl

    magi2_dir = Path("/home/alissonerdx/MAGI-2")
    if magi2_dir.is_dir():
        pl.ensure_magi2_imports(magi2_dir)
        from inference.pipeline.pipeline import _shift, denoise  # type: ignore
    else:
        def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
            return shift * t / (1 + (shift - 1) * t)

        denoise = None

    class _MockSeq:
        def forward(self, model, video, video_t, audio, audio_t):
            # Deterministic nonlinear velocity depending on latents and time
            vv = 0.25 * video + 0.1 * video_t.view(1, -1, 1, 1)
            av = 0.20 * audio + 0.05 * float(audio_t)
            return vv, av

    seq = _MockSeq()
    torch.manual_seed(0)
    v0 = torch.randn(48, 3, 8, 12, dtype=torch.float32)
    a0 = torch.randn(15, 64, dtype=torch.float32)
    steps = 4
    v_shift, a_shift = 7.0, 3.0

    # 1. Exact parity vs official MAGI-2 denoise()
    if denoise is not None:
        v_off, a_off = denoise(None, seq, video=v0.clone(), audio=a0.clone(), first_frame=None, steps=steps, video_shift=v_shift, audio_shift=a_shift)
    else:
        v_off, a_off = None, None

    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    v_ts, a_ts = _shift(schedule, v_shift), _shift(schedule, a_shift)

    # Full uninterrupted inline loop
    v_full, a_full = v0.clone(), a0.clone()
    for i in range(steps):
        vv, av = seq.forward(None, v_full, v_ts[i].repeat(v_full.shape[1]), a_full, float(a_ts[i]))
        v_full = v_full - vv * (v_ts[i] - v_ts[i + 1])
        a_full = a_full - av * (a_ts[i] - a_ts[i + 1])

    if v_off is not None:
        assert torch.equal(v_full, v_off), f"Video mismatch vs official denoise: max={(v_full-v_off).abs().max()}"
        assert torch.equal(a_full, a_off), f"Audio mismatch vs official denoise: max={(a_full-a_off).abs().max()}"
        print("[PASS] inline Euler loop is BIT-EXACT vs official MAGI-2 denoise()")

    # 2. Checkpoint at step 2 -> resume steps 3..4 -> bit-exact match + cleanup
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = pl._make_checkpoint_path(
            Path("magi2_w4a8_int.safetensors"), 192, 128, 2.0, 12.5, steps, 42, 1,
            [torch.zeros(4, 16)], None, "Off (Exact)", checkpoint_dir=td,
        )
        v_run, a_run = v0.clone(), a0.clone()
        previews: list[tuple] = []
        for i in range(2):
            vv, av = seq.forward(None, v_run, v_ts[i].repeat(v_run.shape[1]), a_run, float(a_ts[i]))
            if i + 1 == 2:
                x0_hat = v_run - vv * v_ts[i]
                img = pl._render_step_preview(x0_hat, magi2_dir, torch.device("cpu"), i + 1, out_dir=td)
                assert isinstance(img, Image.Image) and img.mode == "RGB"
                pl._emit_preview(lambda c, t, preview=None: previews.append(preview), None, 80, 160, ("JPEG", img, 512))
            v_run = v_run - vv * (v_ts[i] - v_ts[i + 1])
            a_run = a_run - av * (a_ts[i] - a_ts[i + 1])
            pl._save_step_checkpoint(ckpt_path, i + 1, [v_run], [a_run], {"steps": steps, "batch_n": 1})

        assert ckpt_path.is_file(), "Checkpoint file was not saved!"
        assert len(previews) == 1 and previews[0][0] == "JPEG" and previews[0][2] == 512
        assert (Path(td) / "magi2_preview_step02.jpg").is_file()

        loaded = pl._load_step_checkpoint(ckpt_path, steps, 1, tuple(v0.shape), tuple(a0.shape))
        assert loaded is not None and loaded[0] == 2
        start_step, l_vids, l_auds = loaded
        v_res, a_res = l_vids[0], l_auds[0]
        for i in range(start_step, steps):
            vv, av = seq.forward(None, v_res, v_ts[i].repeat(v_res.shape[1]), a_res, float(a_ts[i]))
            v_res = v_res - vv * (v_ts[i] - v_ts[i + 1])
            a_res = a_res - av * (a_ts[i] - a_ts[i + 1])
        ckpt_path.unlink(missing_ok=True)
        assert not ckpt_path.exists()
        assert torch.equal(v_res, v_full), "Resumed video did not match uninterrupted run!"
        assert torch.equal(a_res, a_full), "Resumed audio did not match uninterrupted run!"

        # Wrong step count must reject stale checkpoint cleanly
        pl._save_step_checkpoint(ckpt_path, 2, [v_run], [a_run], {"steps": steps, "batch_n": 1})
        assert pl._load_step_checkpoint(ckpt_path, steps + 2, 1, tuple(v0.shape), tuple(a0.shape)) is None
        print("[PASS] checkpoint save/resume (BIT-EXACT) + stale rejection + live preview JPEG")


def test_nodes_sampler_optional_inputs() -> None:
    import importlib.util

    pkg_name = REPO_ROOT.name.replace("-", "_")
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name, str(REPO_ROOT / "__init__.py"), submodule_search_locations=[str(REPO_ROOT)]
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
    pkg = sys.modules[pkg_name]
    cls = pkg.NODE_CLASS_MAPPINGS["MAGI2W4A8Sampler"]
    opt = cls.INPUT_TYPES()["optional"]
    keys = list(opt.keys())
    assert keys[-2:] == ["save_resume_checkpoint", "preview_step"], f"Unexpected tail keys: {keys[-4:]}"
    assert opt["save_resume_checkpoint"][1]["default"] is False
    assert opt["preview_step"][1]["default"] == 0
    print("[PASS] MAGI2W4A8Sampler optional inputs backward-compatible")


def test_checkpoint_hash_changes_on_sampling_params() -> None:
    from backend import pipeline as pl

    with tempfile.TemporaryDirectory() as td:
        prompt = [torch.zeros(4, 16)]
        base = pl._make_checkpoint_path(
            Path("magi2_qtip_2bit.safetensors"), 640, 352, 5.0, 12.5, 16, 42, 1,
            prompt, None, "Off (Exact)", checkpoint_dir=td,
            video_shift=7.0, audio_shift=3.0, sampler_name="euler",
            scheduler="magi2_shifted", top_k=8, attention_backend="Default",
        )
        same = pl._make_checkpoint_path(
            Path("magi2_qtip_2bit.safetensors"), 640, 352, 5.0, 12.5, 16, 42, 1,
            prompt, None, "Off (Exact)", checkpoint_dir=td,
            video_shift=7.0, audio_shift=3.0, sampler_name="euler",
            scheduler="magi2_shifted", top_k=8, attention_backend="Default",
        )
        assert base == same, "Identical params must produce identical checkpoint hash"

        variants = [
            {"video_shift": 5.0},
            {"audio_shift": 4.0},
            {"top_k": 4},
            {"scheduler": "beta"},
            {"sampler_name": "res_multistep"},
            {"attention_backend": "Sol Sparse"},
            {"loras": [{"path": "foo.safetensors", "strength": 0.8}]},
        ]
        for kw in variants:
            other = pl._make_checkpoint_path(
                Path("magi2_qtip_2bit.safetensors"), 640, 352, 5.0, 12.5, 16, 42, 1,
                prompt, None, "Off (Exact)", checkpoint_dir=td, **kw,
            )
            assert other != base, f"Checkpoint hash failed to change for {kw}"
    print("[PASS] checkpoint hash sensitivity (shift, scheduler, sampler, top_k, attention, lora)")


def test_batch_preview_grid() -> None:
    from backend import pipeline as pl

    torch.manual_seed(1)
    xs = [torch.randn(48, 3, 8, 12, dtype=torch.float32) for _ in range(4)]
    with tempfile.TemporaryDirectory() as td:
        grid = pl._render_batch_preview(
            xs, [42, 43, 44, 45], Path("/home/alissonerdx/MAGI-2"),
            torch.device("cpu"), 5, out_dir=td,
        )
        tile = pl._latent_preview_rgb(xs[0][:, 1])
        assert isinstance(grid, Image.Image) and grid.mode == "RGB"
        assert grid.size == (2 * tile.size[0], 2 * tile.size[1]), f"Unexpected grid size {grid.size} vs tile {tile.size}"
        assert (Path(td) / "magi2_preview_step05.jpg").is_file()
    print("[PASS] multi-clip batch preview 2x2 contact sheet")


if __name__ == "__main__":
    test_lazy_import_no_torch()
    test_exact_pinned_linux_and_win_structure()
    test_euler_parity_and_checkpoint_resume_and_preview()
    test_nodes_sampler_optional_inputs()
    test_checkpoint_hash_changes_on_sampling_params()
    test_batch_preview_grid()
    print("\nALL CHECKPOINT/PREVIEW/PIN TESTS PASSED!")
