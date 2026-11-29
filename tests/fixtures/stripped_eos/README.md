# Reviewed scanner fixture

`token_id_scanner_v033.py` is the unmodified Apache-2.0 vLLM scanner from
[`v0.33.0`](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/parser/engine/token_id_scanner.py).
SHA256: `5800a7db3ab9dd505f9f6dbdcdcda5b98a4c530e4417d2e0dfadc3b53a7c972e`.
The same file is present in v0.34.0. Keep its copyright/license header intact.

This fixture lets CI check patch provenance, fail-closed application and the
stripped-EOS collision without installing vLLM, torch, a tokenizer or weights.
It is loaded as a standalone module in an isolated test; never as serving code.
