# Stripped final EOS / literal spelling regression (patch 25)

A real final EOS ID can remain in the engine's token array after the serving
detokenizer removes its text. The scanner must not align that ID with an earlier
ordinary-BPE spelling of the same marker. Otherwise an emitted answer can be
reclassified as reasoning or lose literal bytes. This is separate from a model
that actually emits EOS before generating an answer.

## Model-free checks

Requires Python and pytest, plus the `patch` program already used by the build:

```sh
python3 -m pip install pytest
python3 tests/issue31_stripped_eos/run_scanner_qa.py
```

The runner patches a temporary copy of the pinned source fixture. It checks
150 cases: both EOS spellings, ordinary text lookalikes in reasoning/content,
Unicode, visible/hidden final tokens, multiple trailing DROP IDs, multiple
chunkings, token accounting, empty outputs, source drift and idempotence.
It does not import vLLM or torch, load weights, or need a GPU/network connection.
The GitHub Actions workflow runs this entry point.

`repro_scanner.py PATH_TO_SCANNER` is a smaller standalone reproducer. Exit1
means the demonstrated invariant is broken, not that model inference failed.

## Installed-code integration

Use the built image and compatible local tokenizer metadata, mounted read-only:

```sh
docker run --rm --network none --runtime runc --entrypoint python3 \
  -e VLLM_TARGET_DEVICE=cpu -e CUDA_VISIBLE_DEVICES= \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e QWEN_TOKENIZER=/tokenizer \
  -v "$PWD/tests:/tests:ro" \
  -v /path/to/local/tokenizer-metadata:/tokenizer:ro \
  qwen38-flash-dgx:v0.33 /tests/issue31_stripped_eos/integration.py
```

The 145 checks check the installed composed Qwen parser, not an overlaid
source module. They cover text and tool arguments, thinking on/off, both EOS
IDs, Unicode and five streaming chunk sizes against full-output parsing. A real
early reasoning EOS must remain incomplete; the fix must not invent an answer.

The broader validation also compares the upstream parser-engine suite and the
existing safe-output, schema, Chat and Responses suites against the reference.
See [validation and limits](../../docs/validation/ISSUE31-STRIPPED-EOS-20261129.md).
