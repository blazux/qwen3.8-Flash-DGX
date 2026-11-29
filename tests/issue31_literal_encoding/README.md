# Literal Chat encoding regression tests

These tests use public synthetic data and never execute offered tools. They are
independent of the private benchmark folders and do not require model weights.

From the repository root, run the local tests with Python, Jinja2, jsonschema
and referencing available:

```bash
python3 -m unittest discover -s tests/issue31_literal_encoding -p 'test_*.py' -v
```

The `Optional literal encoding regressions` GitHub Actions workflow runs this
CPU suite. Checks requiring the installed vLLM parser dependencies are explicitly
skipped there; the image-level checks below cover those separately.

The template tests compare the typed renderer against the independent pinned
Jinja fixture across 144 combinations. They also check which literal spellings
are data, genuine control boundaries, multi-call history and unsupported shapes.
The fixture's origin and SHA-256 are recorded in `fixtures/SOURCE.json`.

## Actual installed vLLM pipeline, CPU only

`check_renderer_cpu.py` runs in the rebuilt vLLM 0.33 image containing patch 26.
It uses the installed package rather than adding the repository's `src` to
`PYTHONPATH`. Mount an already-local copy of the pinned tokenizer metadata; only
`tokenizer.json`, `tokenizer_config.json`, `config.json` and the template metadata
are needed. The template may be embedded in `tokenizer_config.json` or stored as
`chat_template.jinja`.

```bash
docker run --rm --network none --runtime runc --read-only --cap-drop ALL \
  --cpuset-cpus 0-3 --memory 4g --tmpfs /tmp:rw,size=1g \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$PWD/tests/issue31_literal_encoding:/tests:ro" \
  -v "/path/to/pinned/tokenizer-metadata:/tokenizer:ro" \
  --entrypoint python3 qwen38-flash-dgx:v0.33-literal \
  /tests/check_renderer_cpu.py --tokenizer /tokenizer --out /tmp/result.json
```

This check loads no weights, makes no model requests and asserts CUDA was never
initialized. Model availability and engine preflight checks are stubbed; request
builders, rendering and native grammar/parser methods are the installed code.
Its stdout report contains counts, hashes and booleans. It checks:

- Actual HF/Jinja equality and ordinary token encoding for the option matrix
  and all 33 added-token spellings.
- Unchanged disabled/clean token IDs, immutable tool history, eight concurrent
  async renders and concurrent ordinary-backend encoding.
- Real Chat and token-count request builders through `OnlineRenderer`, including
  internally injected `tokenize=False`, original-schema grammar attachment and
  matching count/input IDs.
- Chat context enforcement versus untruncated oversized token counting, and
  rejection of unsupported tokenization transformations.
- The exact forced-tool fixture through `OpenAIServingChat.render_chat_request`
  with the repository effort-alias template and real `FrontendArgs` defaults.
  This regression includes the globally injected `cohere_format="cmd4"` default,
  plus rejection of unknown options and non-default Cohere values.

The full frontend fixture is included in `renderer_fixtures.py`. An optional
`--bench-dir /path/to/frozen/public/suite` can substitute a suite exposing
`chat_bench.py` and `chat_workloads.py`; it is not required for normal regression
coverage. CPU preprocessing and parser checks do not establish generation
quality, live SSE behavior or GPU performance. Those results belong in the
[Chat integration validation](../../docs/validation/ISSUE31-CHAT-ENCODING-20261129.md).
