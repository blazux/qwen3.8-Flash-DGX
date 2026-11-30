#!/usr/bin/env python3
"""Launch regression tests for extreme GB10/SM121 profiles and serve.sh flags."""
import json
import unittest

from tests.test_flash_launch import LaunchTest


class ExtremeLaunchTest(LaunchTest):
    def test_extreme_lossless_profile_flags(self):
        r = self.run_script("flash", "serve", "extreme-lossless")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        image_idx = args.index("test-image")
        docker_part = args[:image_idx]
        vllm_part = args[image_idx:]
        self.assertIn("VLLM_PLE_MMAP_CACHE_MB=2048", docker_part)
        self.assertIn("VLLM_MTP_DENSE_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_MTP_DRAFT_VOCAB=/opt/llm/draft_vocab_65536.npy", docker_part)
        self.assertIn("VLLM_MTP_DRAFT_VOCAB_QUANT=nvfp4", docker_part)
        self.assertNotIn("--moe-backend", vllm_part)
        kcfg = json.loads(vllm_part[vllm_part.index("--kernel-config") + 1])
        self.assertEqual(kcfg["linear_backend_per_quant"]["nvfp4_w4a16"], "b12x")
        self.assertNotIn("--linear-backend", vllm_part)
        self.assertIn("--language-model-only", vllm_part)
        # Lossless profile must NOT quantize target lm_head, HC, embed, or dense side layers.
        self.assertFalse(any(a.startswith("VLLM_TARGET_LM_HEAD_QUANT=") for a in docker_part))
        self.assertFalse(any(a.startswith("VLLM_HC_QUANT=") for a in docker_part))
        self.assertFalse(any(a.startswith("VLLM_SIDE_EXTRA_QUANT=") for a in docker_part))
        self.assertFalse(any(a.startswith("VLLM_EMBED_FP8=") for a in docker_part))
        self.assertFalse(any(a.startswith("VLLM_SIDE_FP8_TO_NVFP4=") for a in docker_part))

    def test_extreme_fast_profile_flags(self):
        r = self.run_script("flash", "serve", "extreme-fast")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        image_idx = args.index("test-image")
        docker_part = args[:image_idx]
        vllm_part = args[image_idx:]
        self.assertEqual(vllm_part[vllm_part.index("--moe-backend") + 1], "marlin")
        kcfg = json.loads(vllm_part[vllm_part.index("--kernel-config") + 1])
        self.assertEqual(kcfg["linear_backend_per_quant"]["nvfp4_w4a16"], "b12x")
        self.assertIn("VLLM_TARGET_LM_HEAD_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_HC_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_SIDE_EXTRA_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_MTP_DENSE_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_EMBED_FP8=1", docker_part)
        self.assertIn("VLLM_PLE_MMAP_CACHE_MB=2048", docker_part)
        self.assertFalse(any(a.startswith("VLLM_SIDE_FP8_TO_NVFP4=") for a in docker_part))

    def test_extreme_max_profile_and_fly_override(self):
        r = self.run_script(
            "flash", "serve", "extreme-max",
            "FP8_HYBRID_DISPATCH=1",
            "FP8_B12X_MAX_M=8",
            "MOE_TOPK_OVERRIDE=8",
            "SPEC_REJECTION_METHOD=fly",
            "FLY_WINDOW=2",
            "FLY_ENTROPY_THRESHOLD=0.3",
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        docker_part = args[:args.index("test-image")]
        vllm_part = args[args.index("test-image"):]
        self.assertNotIn("--moe-backend", vllm_part)
        kcfg = json.loads(vllm_part[vllm_part.index("--kernel-config") + 1])
        self.assertEqual(kcfg["linear_backend_per_quant"]["nvfp4_w4a16"], "b12x")
        self.assertIn("VLLM_TARGET_LM_HEAD_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_HC_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_SIDE_EXTRA_QUANT=nvfp4", docker_part)
        self.assertIn("VLLM_FP8_HYBRID_DISPATCH=1", docker_part)
        self.assertIn("VLLM_FP8_B12X_MAX_M=8", docker_part)
        self.assertIn("VLLM_MOE_TOPK_OVERRIDE=8", docker_part)
        spec = json.loads(vllm_part[vllm_part.index("--speculative-config") + 1])
        self.assertEqual(spec["rejection_sample_method"], "fly")
        self.assertEqual(spec["fly_window_size"], 2)
        self.assertEqual(spec["fly_entropy_threshold"], 0.3)


if __name__ == "__main__":
    unittest.main()
