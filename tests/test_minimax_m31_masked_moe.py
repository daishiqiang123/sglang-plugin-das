import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.moe.minimax_m31_moe import _masked_gemm


class TestMiniMaxMaskedMoE(unittest.TestCase):
    def test_native_dispatch_and_g1_persistent_override(self):
        fallback = Mock()
        run = Mock()
        weights_scale = torch.empty(16, 6144, 1, device="meta")
        counts = torch.empty(16, dtype=torch.int32, device="meta")

        with patch.dict(os.environ, {"M31_ALIGN_MASKED_GEMM": "1", "M31_ALIGN_G1_PERSISTENT": "5"}):
            with patch.dict(sys.modules, {"m31_w4a8_capacity_128": SimpleNamespace(run=run)}):
                for cap, width, expected, default, persistent in (
                    (1024, 6144, 33, 12, 5),
                    (1024, 6144, 32, 12, 12),
                    (2048, 6144, 33, 12, 12),
                    (1024, 3072, 33, 5, 5),
                ):
                    with self.subTest(cap=cap, width=width, expected=expected):
                        x = torch.empty(16, cap, width, dtype=torch.int8, device="meta")
                        scale = torch.empty(16, cap, device="meta")
                        weight = torch.empty(16, 6144, width // 2, dtype=torch.int8, device="meta")
                        output = torch.empty(16, cap, 6144, dtype=torch.bfloat16, device="meta")
                        _masked_gemm(fallback, (x, scale), (weight, weights_scale),
                                     output, counts, expected, default)
                        args = run.call_args.args
                        self.assertIs(args[0], x)
                        self.assertIs(args[2], output)
                        self.assertEqual(args[3].shape, (16, cap, 1))
                        self.assertIs(args[5], counts)
                        self.assertEqual(args[6:], (2, persistent))
        fallback.assert_not_called()

    def test_current_deepgemm_for_disabled_or_invalid_layout(self):
        fallback = Mock()
        x = torch.empty(16, 1024, 6144, dtype=torch.int8, device="meta")
        scale = torch.empty(16, 1024, device="meta")
        weight = torch.empty(16, 6144, 3072, dtype=torch.int8, device="meta")
        weight_scale = torch.empty(16, 6144, 1, device="meta")
        output = torch.empty_like(x, dtype=torch.bfloat16)
        counts = torch.empty(16, dtype=torch.int32, device="meta")
        for flag, current_weight in (("0", weight), ("1", weight[:, :, ::2])):
            with self.subTest(flag=flag), patch.dict(os.environ, {"M31_ALIGN_MASKED_GEMM": flag}):
                _masked_gemm(fallback, (x, scale), (current_weight, weight_scale),
                             output, counts, 33, 12)
                args = fallback.call_args.args
                self.assertIs(args[1][0], current_weight)
                self.assertEqual(args[-1], 33)
        self.assertEqual(fallback.call_count, 2)
