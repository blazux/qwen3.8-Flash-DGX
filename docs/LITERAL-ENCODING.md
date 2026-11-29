# Optional literal encoding for Chat

Literal encoding is an explicit option for text Chat requests that need to
quote strings such as `<|im_end|>`, `<tool_call>` or `</parameter>` as data.
It is under qualification and is **not the default recipe or a general fix for
every premature-EOS case**. The optimized `mtp-fast` profile remains unchanged.

## When to use it

Consider this option when a request needs literal protocol text, for example:

- Editing source code or a chat-template file containing `<|im_end|>` inside a
  string, without treating it as the end of the conversation.
- Discussing logs or documentation that quote `<tool_call>` as text.
- Returning a tool argument whose value includes a literal `</parameter>`
  alongside quotes, backslashes or line breaks.

Enable it selectively for requests affected by literal-marker handling. For
ordinary chat or tool requests that do not need this behavior, keep the normal
profile and omit the request flag. This option is not a general quality or
speed upgrade. It cannot guarantee that the model copies the requested bytes.

**Performance tradeoff:** protected requests can use more prompt/output tokens,
take longer to finish and deliver tool arguments later. On the measured edit
fixture, prompt size grew **434 → 521 tokens (+20%)**, total latency grew
**1–11%**, and the first arguments in solo streaming arrived at
**2.13 s instead of 0.61 s**. The complete argument object arrived in one delta
instead of 20–22 incremental deltas. These are workload-specific observations,
not a maximum overhead bound. Extra tokens reduce usable content capacity even
though the configured context ceiling is unchanged.

Complex marker edits were exact in **7/14** protected calls, versus 0/14 in the
comparison arm. That improvement is insufficient to recommend enabling the
option globally. The live qualification is partial; see
[measurements and remaining failures](validation/ISSUE31-CHAT-ENCODING-20261129.md).

## How it works

The option separates message data from real dialogue controls. For tools, it
uses an internal JSON argument representation and the existing native grammar
and schema-aware parser. Clients continue to send their original tool schemas
and receive arguments validated against those schemas. There is no custom
sampler, replacement of sampled EOS tokens, or automatic retry of a stopped
generation. The model can still generate an incorrect value or stop early.

## Enable the server and the request

Use a rebuilt image containing Dockerfile patch 26. An older image with the same
`v0.33` tag is insufficient; `./flash setup` may skip an image whose base already
matches. A separate tag keeps the existing image available:

```bash
docker build -t qwen38-flash-dgx:v0.33-literal .
./flash serve mtp-fast IMAGE=qwen38-flash-dgx:v0.33-literal \
  EXTRA='--tokenizer-mode qwen_literal'
```

`flash` passes `EXTRA` through to vLLM. Preserve any existing `EXTRA` options
when adding the tokenizer-mode flag. The command uses the usual `NAME` and
`PORT` settings and recreates that named container, like any `flash serve` call.

Each protected request must also set:

```json
"chat_template_kwargs": {
  "literal_encoding": true
}
```

Both settings are required. On an ordinary HF server, an unknown template kwarg
can be ignored; the client flag alone does not negotiate or prove support.
The server option does not turn protection on globally. Requests omitting the
flag, or setting it to `false`, use the ordinary renderer path. On the optional
server, clean text requests without tools can also retain their native token
IDs when protection is enabled.

For example, this requests a tool call containing a literal EOS spelling:

```bash
curl http://localhost:18300/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "qwen3.8-flash-next",
  "messages": [
    {"role": "user", "content": "Call read with path /synthetic/<|im_end|>/fixture exactly."}
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "read",
      "description": "Read a file at a path.",
      "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": false
      }
    }
  }],
  "tool_choice": {"type": "function", "function": {"name": "read"}},
  "temperature": 0,
  "max_tokens": 256,
  "stream": true,
  "chat_template_kwargs": {"literal_encoding": true, "enable_thinking": false}
}
JSON
```

Use the normal Chat response contract. For streaming, assemble each function's
argument deltas before JSON-decoding the completed arguments. The internal
envelope is parsed once; literal backslash sequences remain distinct from the
characters they spell. This example does not execute the offered tool.

To return to the ordinary server mode, use the original serving command without
the additional tokenizer-mode option. Existing profiles and their MTP, batch,
KV, CPU and model settings are unchanged by this feature.

## Supported scope

This first implementation is pinned to the reviewed Qwen tokenizer, stock or
repository effort-alias template, and vLLM 0.33 source interfaces. Unsupported
representations and unreviewed templates are rejected when protection is
requested; selecting the optional renderer also checks its vLLM hook interfaces.
Tokenizer-file hashes are checked when the ordinary-encoding backend is first
needed. Clean requests without tools can retain native IDs without constructing
that backend or performing the additional tokenizer-file hash check.

- Text `system`, `user`, `assistant` and `tool` messages are supported, including
  structured tool-call history and grouped tool results. Actual media, prompt
  embeddings, developer-role conversion and legacy `function_call` history are
  outside this mode. Quoting a media marker as ordinary text is supported.
- Tool calls require the native `qwen3_coder` parser and object parameter
  schemas. Some otherwise valid schemas are refused when a sole `arguments`
  envelope could itself validate as the original arguments. Root `$ref`, remote
  references and nested reference scopes are also unsupported. Historical calls
  must identify an offered function and satisfy its original schema.
- A protected tool request cannot add separate structured `response_format` or
  `structured_outputs` constraints. Prompt truncation, padding, extra special-token
  insertion, lowercase conversion, text token offsets, forwarded token/KV metadata, partial assistant
  continuation and custom template/tokenization overrides are rejected.
- The option currently covers Chat Completions and Chat token counting. It is
  not a Responses or raw-Completions mode.

## Context and performance

The configured context limit stays at **500,000 tokens** for `mtp-fast`.
That does not imply identical usable content capacity or identical speed:

| Area | Cost or limitation |
| --- | --- |
| Prompt size | A literal formerly recognized as one added token becomes several ordinary tokens. Tool declarations also gain JSON representation information. Actual prompt usage includes these tokens. |
| Prefill | Protected requests add rendering, tokenization and fidelity checks; additional prompt tokens also increase model work. First use of ordinary encoding initializes its pinned tokenizer backend; a new tool grammar can also have a compilation cost. |
| Generation | Native grammar constraints and JSON escaping can change generated length and MTP acceptance. Token/s alone can hide a change in time to the same completed result. |
| Streaming | Ambiguous tool-argument prefixes can be buffered until the envelope validates. First visible arguments can arrive later even while the stream is active. |
| Concurrency | Extra frontend work, grammar state and changed token lengths need concurrent-request measurements. |

No zero-overhead or quality-equivalence claim is made. The current default path
is retained, and activating this option needs workload-specific validation.
On the measured ordinary-text tool fixture, total latency increased by about
1–11% and visible arguments arrived later. Complex marker edits were exact in
7/14 protected calls, so this mode is not a reliable general copy-fidelity fix.
See the [Chat integration measurements and limitations](validation/ISSUE31-CHAT-ENCODING-20261129.md)
for streaming, concurrency, context accounting and performance results.
