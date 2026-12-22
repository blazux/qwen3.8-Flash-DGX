# Reviewed scanner fixture

`token_id_scanner_v035.py` is the unmodified Apache-2.0 vLLM scanner from
[`v0.35.0`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/parser/engine/token_id_scanner.py).
SHA256: `9c84fc104978bfa64a5c8ca2c9b88f4f3a8bcfcedefe10a54b177dc3228d9e5d`.
It differs from v0.33 and v0.34 only in docstring markup. Keep its copyright/license header intact.

This fixture lets CI check patch provenance, fail-closed application and the
stripped-EOS collision without installing vLLM, torch, a tokenizer or weights.
It is loaded as a standalone module in an isolated test; never as serving code.
