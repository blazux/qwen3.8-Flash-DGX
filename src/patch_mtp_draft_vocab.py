#!/usr/bin/env python3
"""Build-time patch (qwen38-flash-dgx): reduced draft vocabulary for the MTP drafter.

vLLM shares the target model's lm_head with the MTP draft (llm_base_proposer._maybe_share_lm_head),
so every draft step scores all 248,320 vocabulary rows: a 1.27 GiB bf16 read per drafted token,
on a decode step that is memory-bandwidth bound. With VLLM_MTP_DRAFT_VOCAB=<ids.npy> the draft
scores only those rows (a private, sliced copy of the head; the target's lm_head is untouched)
and the logits of every other id are -inf, so the proposer's argmax/sampling code is unchanged.
The target still verifies every drafted token, so outputs are identical to full-vocabulary
drafting; only the acceptance rate can move (down, when the target wants an id outside the set).

usage: patch_mtp_draft_vocab.py <path to vllm/models/qwen4_exp/nvidia/mtp.py>
Inert unless VLLM_MTP_DRAFT_VOCAB is set at runtime.
"""
import sys

TARGET = sys.argv[1]
MARK = "qwen38-flash-dgx: reduced draft vocabulary"
HOOK = '''

# --- qwen38-flash-dgx: reduced draft vocabulary (VLLM_MTP_DRAFT_VOCAB=<ids.npy>) -------------
import os as _dv_os
from vllm.logger import init_logger as _dv_init_logger

_dv_logger = _dv_init_logger(__name__)


def _dv_compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
    st = getattr(self, "_dv_state", None)
    if st is None:
        import numpy as _np

        head = self.lm_head  # the target's lm_head, shared in by the proposer
        prebuilt = getattr(head, "_dv_prebuilt", None)
        if prebuilt is not None:
            st = self._dv_state = prebuilt
            if isinstance(prebuilt[1], tuple):
                self._dv_qmod_ref = prebuilt[1][0]
        else:
            w = head.weight
            ids = torch.from_numpy(_np.load(_dv_os.environ["VLLM_MTP_DRAFT_VOCAB"]).astype(_np.int64))
            ids = ids.to(w.device)
            vocab = int(getattr(self.logits_processor, "org_vocab_size", w.shape[0]))
            ids = ids[(ids >= 0) & (ids < vocab)]
            wk = w.index_select(0, ids).contiguous()
            quant_mode = _dv_os.environ.get("VLLM_MTP_DRAFT_VOCAB_QUANT", "").strip().lower()
            if quant_mode == "nvfp4" and w.dtype in (torch.bfloat16, torch.float16):
                from vllm.model_executor.layers.quantization.online.lm_head import _quantize_nvfp4
                from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel

                packed, scales, gscale = _quantize_nvfp4(wk)
                qmod = torch.nn.Module()
                qmod.weight = torch.nn.Parameter(packed, requires_grad=False)
                qmod.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
                qmod.weight_global_scale = torch.nn.Parameter(gscale, requires_grad=False)
                qmod.output_size_per_partition = int(wk.shape[0])
                qmod.input_size_per_partition = int(wk.shape[1])
                qmod.params_dtype = wk.dtype
                qkern = init_nvfp4_linear_kernel(use_a16=True)
                qkern.process_weights_after_loading(qmod)
                self._dv_qmod_ref = qmod
                st = self._dv_state = (ids, (qmod, qkern, wk.dtype), vocab)
                _dv_logger.info(
                    "MTP reduced draft vocabulary (nvfp4): %d of %d rows (%.0f -> %.0f MiB per draft step)",
                    ids.numel(), vocab,
                    w.shape[0] * w.shape[1] * w.element_size() / 2**20,
                    (packed.nbytes + scales.nbytes) / 2**20,
                )
            else:
                st = self._dv_state = (ids, wk, vocab)
                _dv_logger.info(
                    "MTP reduced draft vocabulary: %d of %d rows (%.0f -> %.0f MiB per draft step)",
                    ids.numel(), vocab,
                    w.shape[0] * w.shape[1] * w.element_size() / 2**20,
                    wk.numel() * wk.element_size() / 2**20,
                )
    ids, wk, vocab = st
    if isinstance(wk, tuple):
        qmod, qkern, in_dtype = wk
        red = qkern.apply_weights(qmod, hidden_states.to(in_dtype), None)
    else:
        red = torch.nn.functional.linear(hidden_states.to(wk.dtype), wk)
    full = red.new_full((red.shape[0], vocab), float("-inf"))
    full.index_copy_(1, ids, red)
    return full


if _dv_os.environ.get("VLLM_MTP_DRAFT_VOCAB"):
    Qwen3_8FlashNextMTP.compute_logits = _dv_compute_logits  # type: ignore[method-assign]
    _dv_logger.info("MTP reduced draft vocabulary enabled: %s", _dv_os.environ["VLLM_MTP_DRAFT_VOCAB"])
'''

src = open(TARGET).read()
if MARK in src:
    print("  draft-vocab hook already installed"); sys.exit(0)
import re
m = re.search(r"^class (\w+MTP)\(", src, re.M)
assert m, "MTP class not found (expected 'class <Name>MTP(')"
MTP_CLASS = m.group(1)   # Qwen4ExpMTP
open(TARGET, "w").write(src.rstrip("\n") + HOOK.replace("Qwen3_8FlashNextMTP", MTP_CLASS))
import ast; ast.parse(open(TARGET).read())
print("  draft-vocab hook INSTALLED in", TARGET, "(inert unless VLLM_MTP_DRAFT_VOCAB is set)")
