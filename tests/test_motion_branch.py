"""CPU regression tests for the CaMo-JEPA motion branch. No checkpoints required."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.camo_jepa import CaMoJEPAConfig
from src.camo_jepa.perception import FlowTokenEncoder, GatedCrossAttentionFusion
from src.camo_jepa.perception.motion_encoder import select_flow
from src.camo_jepa.pipeline import load_checkpoint, save_checkpoint


class MotionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_decoder_modes_and_units(self):
        full = torch.randn(2, 2, 64, 96)
        coarse = torch.randn(2, 2, 8, 12)
        for output in ((full, coarse), [full * 0, full], full):
            self.assertIs(select_flow(output, "full", 2, 64, 96), full)
        self.assertIs(select_flow((full, coarse), "legacy_raw", 2, 64, 96), coarse)
        self.assertTrue(torch.equal(select_flow((full, coarse), "coarse_px", 2, 64, 96), coarse * 8))
        for output in ([full], (full, full), (coarse, full)):
            with self.assertRaises(ValueError):
                select_flow(output, "coarse_px", 2, 64, 96)

    def test_presets(self):
        for source, patch_size, pos, side in (
            ("full", 16, True, 16), ("coarse_px", 2, True, 16), ("legacy_raw", 16, False, 2),
        ):
            with patch.dict(os.environ, MOTION_SOURCE=source):
                cfg = CaMoJEPAConfig()
            self.assertEqual((cfg.motion_patch_size, cfg.motion_pos), (patch_size, pos))
            self.assertEqual(cfg.motion_grid, (side, side))
            size = 256 if source == "full" else 32
            tokens = FlowTokenEncoder(token_dim=32, patch_size=patch_size)(torch.randn(1, 2, 2, size, size))
            self.assertEqual(tokens.shape, (1, 2, side * side, 32))

        with patch.dict(os.environ, MOTION_SOURCE="coarse_px", MOTION_PATCH_SIZE="4", MOTION_POS="0"):
            cfg = CaMoJEPAConfig(image_size=(256, 128))
            self.assertEqual(cfg.motion_grid, (4, 8))
            self.assertEqual(cfg.static_grid, (8, 16))
            self.assertFalse(cfg.motion_pos)
        with self.assertRaises(ValueError):
            CaMoJEPAConfig(motion_source="coarse_px", freeze_flow_estimator=False)
        with self.assertRaises(ValueError):
            FlowTokenEncoder(patch_size=3)(torch.randn(1, 1, 2, 32, 32))

    def test_zero_gate_positions_and_gradient(self):
        q = torch.randn(1, 2, 32, 32)
        encoder = FlowTokenEncoder(token_dim=32, patch_size=2)
        motion = encoder(torch.randn(1, 2, 2, 4, 8))
        fusion = GatedCrossAttentionFusion(32, static_grid=(4, 8), motion_grid=(2, 4))
        self.assertTrue(torch.equal(fusion(q, motion), q))
        with torch.no_grad():
            fusion.gate.fill_(0.5)
        plain = GatedCrossAttentionFusion(32)
        plain.load_state_dict(fusion.state_dict())
        reversed_motion = motion.flip(2)
        torch.testing.assert_close(plain(q, motion), plain(q, reversed_motion))
        fused = fusion(q, motion)
        self.assertGreater((fused - fusion(q, reversed_motion)).abs().max().item(), 1e-5)
        fused.square().mean().backward()
        self.assertGreater(encoder.proj.weight.grad.norm().item(), 0)

    def test_checkpoint_semantics_and_ema(self):
        model = nn.Module()
        model.config = CaMoJEPAConfig()
        model.flow_encoder = FlowTokenEncoder(token_dim=32)
        model.target_encoder = nn.Linear(2, 2).requires_grad_(False)
        target = model.target_encoder.weight.clone()
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory) / "model.pt", model, 1)
            model.target_encoder.weight.zero_()
            model.config = CaMoJEPAConfig(motion_pos=False)
            with self.assertRaisesRegex(ValueError, "Incompatible motion"):
                load_checkpoint(path, model, strict=False)
            model.config = CaMoJEPAConfig()
            load_checkpoint(path, model)
            torch.testing.assert_close(model.target_encoder.weight, target)
            torch.save({"epoch": 1, "flow_encoder": model.flow_encoder.state_dict()}, path)
            with self.assertRaisesRegex(ValueError, "Legacy checkpoint"):
                load_checkpoint(path, model, strict=False)
            model.config = CaMoJEPAConfig(motion_source="legacy_raw")
            load_checkpoint(path, model)
