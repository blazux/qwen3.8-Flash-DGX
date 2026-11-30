#!/usr/bin/env bash
# Serve Qwen3.8-Flash-Next on a single DGX Spark / GB10 with the PLE table mmapped
# from disk. OpenAI-compatible API on $PORT.
#
#   scripts/serve.sh                          # NVFP4 checkpoint as published, 262k ctx
#   MODE=hybrid scripts/serve.sh              # NVFP4 experts + fp8 side layers (scripts/prepare-hybrid.sh first)
#   MODE=hybrid-mtp scripts/serve.sh          # hybrid + NVFP4 MTP draft experts (scripts/prepare-mtp-graft.sh first)
#   YARN=1 CTX=500000 scripts/serve.sh        # 500k context via YaRN (validated)
#   docker logs -f qwen38-flash               # wait for "Application startup complete"
#
# Tunables (env):
#   MODE=nvfp4        nvfp4 = the checkpoint as published (side layers bf16)
#                     hybrid = side layers in blockwise fp8: +20% decode, +15-20% KV, same
#                     tournament score. Needs the one-time scripts/prepare-hybrid.sh
#                     hybrid-mtp = hybrid with the MTP draft experts in NVFP4 (grafted from
#                     Inferact's checkpoint): ~3.4 GB less on the card, ~4x fewer bytes read
#                     per draft step. Needs scripts/prepare-mtp-graft.sh
#   PREFIX_CACHE=1    1 = --enable-prefix-caching; repeated prefixes skip the prefill.
#   SPLIT_PREFILL=0   1 = opt-in v0.33 checkpoint-boundary workaround; requires a patched image.
#                     See docs/PREFIX-CACHE-WORKAROUND.md for evidence and limits.
#   DET_TOPK=1        1 = deterministic QSA top-k KERNEL (@jschmied, vllm#55122) at full kernel speed.
#                     The default; this alone does not guarantee identical results with prefix reuse.
#   EXACT_TOPK=0      1 = exact torch.topk fallback (also deterministic, but -20-40% long prefill); wins over DET_TOPK
#   DRAFT_VOCAB=1     1 = the MTP drafter scores only the 65,536 most frequent tokens (+20% decode, same
#                     tournament score); 0 = full vocabulary; a path = your own ids.npy (tools/build_draft_vocab.py).
#                     MTP-head only; ignored when DRAFT_MODEL is set (DFlash2 requires the full verifier vocabulary).
#   MADVISE=random    madvise on the mmapped PLE table: random (default; no readahead, cleaner page cache) or normal
#   FAST_ROWS=0       PLE gathers of up to this many unique rows run inline on one thread, larger ones on the
#                     WORKERS pool. 0 = every gather on the pool, so faults on rows the page cache dropped
#                     overlap (+8% decode at 1 stream, +17% aggregate at 4, README); 512 = old inline path
#   EFFORT_ALIAS=1    1 = accept reasoning_effort high/max (-> xhigh) and minimal (-> low): the checkpoint's
#                     template only takes xhigh/medium/low and 400s the rest, including Claude Code's "high"
#   LOG_REQUESTS=0    1 = log every prompt and output (--enable-log-requests --enable-log-outputs, DEBUG on
#                     vLLM's request logger only) for tools/vllm_watch.py. Debugging only: privacy + unbounded logs
#   SERVED_MODEL_NAME=qwen3.8-flash-next   model name exposed by the OpenAI-compatible API
#   PORT=18300        host port for the API
#   CTX=262144        max context length (native). With YARN=1 up to ~500000 (see README)
#   YARN=0            1 = YaRN rope scaling (factor 4) for CTX > 262144
#   SEQS=8            max concurrent sequences. Do NOT leave this at 1-2 when measuring
#                     throughput: requests queue silently and aggregate tok/s flatlines
#   CPUSET=5-9,15-19  docker --cpuset-cpus: pin the container to specific cores. Default is
#                     the GB10's 10 Cortex-X5 performance cores (the SGLang sibling recipe
#                     pinned there in every measured config); CPUSET= (empty) = all 20 cores
#   MAMBA_SSM_DTYPE=  --mamba-ssm-cache-dtype for the GDN recurrent state pool. vLLM
#                     defaults to float32; bfloat16 halves the pool (15.6 GB vs 30.9 GB on
#                     the 27B sibling model), freeing headroom to raise SEQS
#   PROM_MULTIPROC=0  1 = engine-side metrics (vllm:ple_mmap_*) reach /metrics (opt-in; see PROM_ARGS below)
#   KV_CACHE_MEM=     bytes for the KV cache, as --kv-cache-memory-bytes. GPU_MEM is a fraction of
#                     TOTAL device memory, so it also leaves out whatever was already resident;
#                     vLLM prints the exact value it would accept at startup ("Replace
#                     gpu_memory_utilization config with --kv-cache-memory=..."). On a Spark the
#                     headroom it reports is also what the page cache uses for the PLE table, so
#                     claiming it trades prefill for KV. Watch vllm:ple_mmap_gather_seconds_total
#   GPU_MEM=0.80      fraction of the 128 GB pool for weights+KV. 0.85 buys ~2 GiB of KV but the
#                     box drifted into swap after a day at it; 0.875 got OOM-killed on a 300k prefill
#   MTP=2             speculative tokens from the model's MTP head (0 = off)
#   MTP_DRAFT_QUANT=   fp8 or nvfp4 for the MTP draft head on V2 (requires DRAFT_VOCAB=0)
#   BATCH_TOKENS=8192 maximum scheduled tokens per engine step
#   DRAFT_MODEL=      a HF draft model (org/name) for vLLM's dflash speculative decoding:
#                     replaces the MTP head with a block-diffusion draft model (incoai's
#                     DFlash2, 0.6B, ~1.2 GiB — scripts/download-draft.sh). MTP=0 is implied.
#   DRAFT_TOKENS=4    speculative tokens for DRAFT_MODEL (the trained block is 8 =
#                     anchor + 7; 4 is the measured arm on the GB10 - acceptance is
#                     down to ~0.15 by position 4, so the deeper block buys little)
#   KV_DTYPE=auto     auto (=bf16) recommended; fp8_e4m3 = x1.9 KV / 1M ctx at a speed+quality cost (README)
#   PREWARM=0         1 = stream the 48 GiB table once at boot to warm the page cache
#   WORKERS=32        threads for the mmap gather
#   EXTRA=            extra vllm flags passed verbatim
#   DOCKER_EXTRA=     extra docker run flags, whitespace-separated (no shell quoting/expansion;
#                     paths/values must not contain whitespace); e.g. -v /srv/certs:/certs:ro
#   COMPILE_CACHE=    where to keep vLLM's and FlashInfer's caches, Triton's kernels and the CUDA
#                     driver's JIT cache across boots. Unset (default) = inside the container,
#                     which this script recreates every time, so they are rebuilt on every boot
#                     (~37 s of startup, see README). A bare name becomes docker volumes, an
#                     absolute path binds dirs
#   IMAGE=qwen38-flash-dgx:v0.33   MODEL=nvidia/Qwen3.8-Flash-Next-NVFP4   (RadixArk/Qwen3.8-Flash-Next-NVFP4 still supported: MODEL=...)
set -euo pipefail

NAME="${NAME:-qwen38-flash}"
IMAGE="${IMAGE:-qwen38-flash-dgx:v0.33}"
MODEL="${MODEL:-nvidia/Qwen3.8-Flash-Next-NVFP4}"   # default since 2026-09-14; see README "Checkpoints"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-flash-next}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
MODE="${MODE:-nvfp4}"
PREFIX_CACHE="${PREFIX_CACHE:-1}"
DET_TOPK="${DET_TOPK:-1}"
EXACT_TOPK="${EXACT_TOPK:-0}"
DRAFT_VOCAB="${DRAFT_VOCAB:-1}"
MADVISE="${MADVISE:-random}"
FAST_ROWS="${FAST_ROWS:-0}"
EFFORT_ALIAS="${EFFORT_ALIAS:-1}"
LOG_REQUESTS="${LOG_REQUESTS:-0}"
PORT="${PORT:-18300}"
CTX="${CTX:-262144}"
YARN="${YARN:-0}"
SEQS="${SEQS:-8}"
# Default: pin to the Cortex-X5 performance cores (the 27B sibling recipe's
# measured config). Set CPUSET= (empty) to let the container use all 20 cores.
CPUSET="${CPUSET-5-9,15-19}"
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-}"
GPU_MEM="${GPU_MEM:-0.80}"
MTP="${MTP:-2}"
MTP_DRAFT_QUANT="${MTP_DRAFT_QUANT:-}"
FLASHINFER_AUTOTUNE="${FLASHINFER_AUTOTUNE:-0}"
PLE_PREFETCH="${PLE_PREFETCH:-1}"
PLE_CACHE_MB="${PLE_CACHE_MB:-0}"
MOE_BACKEND="${MOE_BACKEND:-}"
LINEAR_BACKEND="${LINEAR_BACKEND:-}"
KERNEL_CONFIG="${KERNEL_CONFIG:-}"
B12X_MOE_A16="${B12X_MOE_A16:-0}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
TARGET_LM_HEAD_QUANT="${TARGET_LM_HEAD_QUANT:-}"
HC_QUANT="${HC_QUANT:-}"
MTP_DENSE_QUANT="${MTP_DENSE_QUANT:-}"
SIDE_EXTRA_QUANT="${SIDE_EXTRA_QUANT:-}"
SIDE_FP8_TO_NVFP4="${SIDE_FP8_TO_NVFP4:-0}"
SIDE_NVFP4_SKIP_SUBSTRS="${SIDE_NVFP4_SKIP_SUBSTRS:-}"
FP8_HYBRID_DISPATCH="${FP8_HYBRID_DISPATCH:-0}"
FP8_B12X_MAX_M="${FP8_B12X_MAX_M:-}"
EMBED_FP8="${EMBED_FP8:-0}"
MOE_TOPK_OVERRIDE="${MOE_TOPK_OVERRIDE:-0}"
SPEC_REJECTION_METHOD="${SPEC_REJECTION_METHOD:-}"
FLY_WINDOW="${FLY_WINDOW:-}"
FLY_ENTROPY_THRESHOLD="${FLY_ENTROPY_THRESHOLD:-}"
BREAKABLE_CUDAGRAPH="${BREAKABLE_CUDAGRAPH:-}"
BATCH_TOKENS="${BATCH_TOKENS:-8192}"
case "$BATCH_TOKENS" in 0*|*[!0-9]*) echo "!! BATCH_TOKENS must be a positive integer"; exit 1 ;; esac
DRAFT_MODEL="${DRAFT_MODEL:-}"
DRAFT_TOKENS="${DRAFT_TOKENS:-4}"
KV_DTYPE="${KV_DTYPE:-auto}"
KV_CACHE_MEM="${KV_CACHE_MEM:-}"
PROM_MULTIPROC="${PROM_MULTIPROC:-0}"
PREWARM="${PREWARM:-0}"
EXTRA="${EXTRA:-}"
DOCKER_EXTRA="${DOCKER_EXTRA:-}"
# Split flags without eval, shell execution or pathname expansion.
DOCKER_ARGS=()
read -r -a DOCKER_ARGS <<< "${DOCKER_EXTRA//$'\n'/ }"

SERVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$SERVE_ROOT/scripts/image-capabilities.sh"
require_split_prefill || exit 1
SPLIT_ENV=()
if [ "${SPLIT_PREFILL:-0}" = 1 ]; then
  SPLIT_ENV=(-e VLLM_DGX_SPLIT_PREFILL=1)
fi
if [ -n "$DRAFT_MODEL" ] && ! image_has_dflash; then
  echo "!! $IMAGE lacks DFlash support (patch 23) — run ./flash setup dflash or rebuild this image from the current Dockerfile."
  exit 1
fi
COMPILE_CACHE="${COMPILE_CACHE:-}"

# Resolve the local snapshot directory and map it to the in-container mount.
REPO_DIR="$HF_CACHE/hub/models--${MODEL//\//--}"
# Pick the revision the cache actually points at (refs/main), not whichever snapshot
# sorts first: a cache that holds two revisions would otherwise serve the wrong one.
SNAP_HOST=""
for REF in main master; do
  REV="$(cat "$REPO_DIR/refs/$REF" 2>/dev/null || true)"
  if [ -n "$REV" ] && [ -d "$REPO_DIR/snapshots/$REV" ]; then SNAP_HOST="$REPO_DIR/snapshots/$REV/"; break; fi
done
SNAP_HOST="${SNAP_HOST:-$(ls -dt "$REPO_DIR"/snapshots/*/ 2>/dev/null | grep -v -- '-fp8hybrid' | head -1 || true)}"
if [ -z "$SNAP_HOST" ]; then
  echo "!! checkpoint not found under $REPO_DIR"
  echo "   run scripts/download-weights.sh first."
  exit 1
fi
SNAP_NAME="$(basename "$SNAP_HOST")"
HYBRID_ENV=()
case "$MODE" in
  nvfp4) ;;
  hybrid|hybrid-mtp)
    SUFFIX="-fp8hybrid"
    if [ "$MODE" = hybrid-mtp ]; then
      case "$MODEL" in RadixArk/*) ;; *) echo "!! MODE=hybrid-mtp only applies to RadixArk/Qwen3.8-Flash-Next-NVFP4 (bf16 MTP drafter); $MODEL already has an fp8 drafter: use MODE=hybrid"; exit 1 ;; esac
      SUFFIX="-fp8hybrid-mtpnvfp4"
    fi
    if [ ! -f "$REPO_DIR/snapshots/${SNAP_NAME}${SUFFIX}/.prepared" ]; then
      [ "$MODE" = hybrid ] && echo "!! hybrid checkpoint not prepared: run scripts/prepare-hybrid.sh first (one-time, ~10 min)" \
        || echo "!! hybrid-mtp checkpoint not prepared: run scripts/prepare-mtp-graft.sh first (needs prepare-hybrid.sh; one-time, ~5 min)"
      exit 1
    fi
    for f in config.json tokenizer.json tokenizer_config.json; do
      [ -e "$REPO_DIR/snapshots/${SNAP_NAME}${SUFFIX}/$f" ] || {
        echo "!! the ${SUFFIX} layout has no $f: it was prepared from an incomplete download (issue #17; vLLM would fail on"
        echo "   'Couldn't instantiate the backend tokenizer'). Fix: scripts/prepare-hybrid.sh (it repairs the directory)$([ "$MODE" = hybrid-mtp ] && echo ', then scripts/prepare-mtp-graft.sh')"
        exit 1; }
    done
    SNAP_NAME="${SNAP_NAME}${SUFFIX}"
    HYBRID_ENV=(-e VLLM_FP8_HYBRID=1 -e VLLM_USE_DEEP_GEMM=0)
    ;;
  *) echo "!! MODE must be nvfp4, hybrid or hybrid-mtp"; exit 1 ;;
esac
SNAP_IN="/hf/hub/models--${MODEL//\//--}/snapshots/$SNAP_NAME"

# Reasoning effort aliases (EFFORT_ALIAS=1). The Qwen3.8-Flash-Next chat template (NVIDIA's, and every
# RadixArk / abliterated copy of it) accepts reasoning_effort xhigh (its default), medium and low, and
# raises on anything else. vLLM hands the request's effort to the template unchanged — on /v1/messages
# that is output_config.effort, which Claude Code sets to "high" — so those requests fail with
# 400 "Unexpected reasoning effort high". When the template carries that check, serve a copy in which
# the one line that resolves the effort maps the rejected values first (high, max -> xhigh;
# minimal -> low); every other effort renders byte-identically. The line is rewritten rather than
# reassigning reasoning_effort in a preamble, so the result never depends on how a Jinja
# implementation scopes a {% set %} over a render argument.
# The copy goes to the first writable of: the HF cache, ~/.cache, the checkout (a cache created by a
# manual `docker run` is root-owned, and this must not silently degrade to a 400 there). It is
# bind-mounted read-only at a fixed path, so the location does not matter to the container or to
# its --restart policy.
TEMPLATE_ARGS=()
TEMPLATE_MNT=()
EFFORT_ALIAS_STATE=off
TEMPLATE_HOST="$REPO_DIR/snapshots/$SNAP_NAME/chat_template.jinja"
EFFORT_RESOLVE_OLD="{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
EFFORT_RESOLVE_NEW="{%- set resolved_reasoning_effort = {'high': 'xhigh', 'max': 'xhigh', 'minimal': 'low'}.get(reasoning_effort|default('xhigh'), reasoning_effort|default('xhigh')) %}"
if [ "$EFFORT_ALIAS" = 1 ]; then
  EFFORT_ALIAS_STATE="n/a (template accepts other efforts)"
  if grep -qF "Supported types are xhigh (default), medium, and low." "$TEMPLATE_HOST" 2>/dev/null; then
    TPL=""
    IFS= read -r -d '' TPL < "$TEMPLATE_HOST" || true   # keeps trailing newlines, unlike $(cat)
    TPL_REST="${TPL#*"$EFFORT_RESOLVE_OLD"}"
    if [ "$TPL_REST" = "$TPL" ] || [[ "$TPL_REST" == *"$EFFORT_RESOLVE_OLD"* ]]; then
      echo "!! EFFORT_ALIAS: the template's effort line is not the expected one; serving it as is (reasoning_effort high will 400)"
      EFFORT_ALIAS_STATE="off (unexpected template)"
    else
      ALIAS_NAME="models--${MODEL//\//--}--${SNAP_NAME}.jinja"
      ALIAS_HOST=""
      for d in "$HF_CACHE/qwen38-flash-dgx/chat-templates" "${XDG_CACHE_HOME:-$HOME/.cache}/qwen38-flash-dgx/chat-templates" "$SERVE_ROOT/.cache/chat-templates"; do
        if mkdir -p "$d" 2>/dev/null && [ -w "$d" ]; then ALIAS_HOST="$d/$ALIAS_NAME"; break; fi
      done
      if [ -n "$ALIAS_HOST" ] \
         && printf '%s%s' "{#- scripts/serve.sh (EFFORT_ALIAS=1): effort line rewritten, high/max -> xhigh, minimal -> low. -#}" \
              "${TPL/"$EFFORT_RESOLVE_OLD"/"$EFFORT_RESOLVE_NEW"}" > "$ALIAS_HOST.tmp" 2>/dev/null \
         && mv -f "$ALIAS_HOST.tmp" "$ALIAS_HOST"; then
        TEMPLATE_ARGS=(--chat-template /qwen38/chat_template.jinja)
        TEMPLATE_MNT=(-v "$ALIAS_HOST:/qwen38/chat_template.jinja:ro")
        EFFORT_ALIAS_STATE="on ($ALIAS_HOST)"
      else
        echo "!! EFFORT_ALIAS: no writable place for the template copy (tried $HF_CACHE/qwen38-flash-dgx, ${XDG_CACHE_HOME:-$HOME/.cache}/qwen38-flash-dgx and $SERVE_ROOT/.cache); serving the checkpoint's template as is (reasoning_effort high will 400)"
        EFFORT_ALIAS_STATE="off (write failed)"
      fi
    fi
  fi
fi

# The image must be a build of this repo's Dockerfile for a supported release.
# Older preview/v0.29 builds have different op names and patches.
BASE="$(docker image inspect -f '{{index .Config.Labels "qwen38.base"}}' "$IMAGE" 2>/dev/null || true)"
case "$BASE" in
  v0.33) ;;
  *) echo "!! $IMAGE has unsupported base '${BASE:-missing or unlabeled}'; rebuild this recipe with ./flash setup"; exit 1 ;;
esac

# The PLE gather is a CPU op + a pageable host->device copy: it MUST run outside CUDA graphs.
# On v0.30 the piecewise graphs are breakable captures and the gather ends a segment by itself
# (src/vllm_ple_mmap.py); the splitting-op list below only matters on the torch.compile/FX path
# (VLLM_USE_BREAKABLE_CUDAGRAPH=0). It is v0.30's default list (CompilationConfig._attention_ops)
# + the two kv_cache_update ops vLLM appends when the list is left unset + our PLE gather.
SPLIT='["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output","vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv","vllm::qwen4_exp_ple_short_conv","vllm::qwen4_exp_qsa_with_output","vllm::linear_attention","vllm::qwen_gdn_attention_core","vllm::qwen_gdn_attention_core_fused_norm_packed","vllm::gdn_attention_core_xpu","vllm::olmo_hybrid_gdn_full_forward","vllm::sparse_attn_indexer","vllm::rocm_aiter_sparse_attn_indexer","vllm::deepseek_v4_attention","vllm::hpc_rope_norm_forward","vllm::unified_kv_cache_update","vllm::unified_mla_kv_cache_update","vllm::ple_mmap_lookup_ids"]'
CC="${CC:--cc.cudagraph_mode=PIECEWISE -cc.splitting_ops=$SPLIT}"

# YaRN (Qwen's published recipe) to go past the native 262144.
OVR_ARGS=()
YARN_OVR='{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}'
ALLOW_LONG=0
if [ "$YARN" != 0 ]; then OVR_ARGS=(--hf-overrides "$YARN_OVR"); ALLOW_LONG=1; fi

# MTP + YaRN: dict hf_overrides are not propagated to the draft model, whose
# max_model_len then stays 262144 and vLLM aborts with
# "--mamba-block-size can only be set with --enable-prefix-caching". Forcing the
# draft's max_model_len through the speculative config fixes that startup check.
# This sets the length limit only; it does not copy YaRN's RoPE parameters to MTP.
# DRAFT_MODEL (a separate draft-model repo, e.g. incoai's DFlash2) replaces the MTP
# head entirely: vLLM's dflash speculative method, a block-diffusion drafter verified
# against the target's hidden states. It takes the same YaRN
# max_model_len treatment as the MTP draft, and the draft snapshot is already on disk
# under the HF cache mount, so no second mount or download at serve time.
# STATUS 2026-10-27: the guard is opened in the image by patch 23
# (src/patch_dflash_qwen4exp.py: allowlist + target aux-hidden-state seam + QSA ring,
# per vllm-project/vllm#56088, recipe PixelML/deepspec-qwen38-flash-next/serving).
# dflash is V2-runner-only, so the V2 runner is pinned here; rebuild the image
# (./flash setup dflash or docker build) after pulling so patch 23 is present.
# MEASURED 2026-10-28 (GX10, matched serving settings, context 500k, DRAFT_TOKENS=4):
# 57.0 vs 45.2 tok/s with MTP=2 (+26% single-request throughput, including latency).
# No quality degradation observed in validation; DFlash uses more GPU memory.
SPEC=()
DRAFT_ENV=()
MTP_QUANT_JSON=""
case "$MTP_DRAFT_QUANT" in
  "") ;;
  fp8|nvfp4)
    if [ "$MTP" = 0 ] || [ -n "$DRAFT_MODEL" ]; then
      echo "!! MTP_DRAFT_QUANT requires MTP enabled and no DRAFT_MODEL"
      exit 1
    fi
    if [ "$DRAFT_VOCAB" = 0 ] || [ -z "$DRAFT_VOCAB" ]; then
      MTP_QUANT_JSON=",\"draft_lm_head_quantization\":\"$MTP_DRAFT_QUANT\""
      DRAFT_ENV=(-e VLLM_USE_V2_MODEL_RUNNER=1)
    elif [ "$MTP_DRAFT_QUANT" = nvfp4 ]; then
      # Slice first, then NVFP4-quantize only the reduced vocabulary copy in
      # patch_mtp_draft_vocab.py (saves ~240 MiB and ~3.5x faster draft head).
      DRAFT_ENV=(-e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_MTP_DRAFT_VOCAB_QUANT=nvfp4)
    else
      echo "!! MTP_DRAFT_QUANT=fp8 requires DRAFT_VOCAB=0 (use nvfp4 with DRAFT_VOCAB=1)"
      exit 1
    fi
    ;;
  *) echo "!! MTP_DRAFT_QUANT must be fp8 or nvfp4"; exit 1 ;;
esac
SPEC_EXTRA_JSON=""
if [ -n "$SPEC_REJECTION_METHOD" ]; then
  SPEC_EXTRA_JSON=",\"rejection_sample_method\":\"$SPEC_REJECTION_METHOD\""
  [ -n "$FLY_WINDOW" ] && SPEC_EXTRA_JSON="${SPEC_EXTRA_JSON},\"fly_window_size\":${FLY_WINDOW}"
  [ -n "$FLY_ENTROPY_THRESHOLD" ] && SPEC_EXTRA_JSON="${SPEC_EXTRA_JSON},\"fly_entropy_threshold\":${FLY_ENTROPY_THRESHOLD}"
fi
if [ -n "$DRAFT_MODEL" ]; then
  DRAFT_ENV=(-e VLLM_USE_V2_MODEL_RUNNER=1)  # init_speculator: dflash is a V2-runner path
  DRAFT_HOST=""
  DRAFT_REPO_DIR="$HF_CACHE/hub/models--${DRAFT_MODEL//\//--}"
  for REF in main master; do
    REV="$(cat "$DRAFT_REPO_DIR/refs/$REF" 2>/dev/null || true)"
    if [ -n "$REV" ] && [ -d "$DRAFT_REPO_DIR/snapshots/$REV" ]; then DRAFT_HOST="$DRAFT_REPO_DIR/snapshots/$REV"; break; fi
  done
  DRAFT_HOST="${DRAFT_HOST:-$(ls -dt "$DRAFT_REPO_DIR"/snapshots/*/ 2>/dev/null | head -1 | sed 's:/$::' || true)}"
  if [ -z "$DRAFT_HOST" ] || [ ! -f "$DRAFT_HOST/config.json" ]; then
    echo "!! DRAFT_MODEL '$DRAFT_MODEL' not downloaded: run scripts/download-draft.sh first (one-time, ~1.2 GiB)."
    exit 1
  fi
  DRAFT_IN="/hf/hub/models--${DRAFT_MODEL//\//--}/snapshots/$(basename "$DRAFT_HOST")"
  if [ "$YARN" != 0 ]; then
    SPEC=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_IN\",\"num_speculative_tokens\":${DRAFT_TOKENS},\"max_model_len\":${CTX}${SPEC_EXTRA_JSON}}")
  else
    SPEC=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_IN\",\"num_speculative_tokens\":${DRAFT_TOKENS}${SPEC_EXTRA_JSON}}")
  fi
  echo ">> DRAFT_MODEL $DRAFT_MODEL replaces the MTP head (MTP=$MTP ignored); speculative config: method=dflash, $DRAFT_TOKENS draft tokens"
elif [ "$MTP" != 0 ]; then
  if [ "$YARN" != 0 ]; then
    SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP},\"max_model_len\":${CTX}${MTP_QUANT_JSON}${SPEC_EXTRA_JSON}}")
  else
    SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}${MTP_QUANT_JSON}${SPEC_EXTRA_JSON}}")
  fi
fi

# CPUSET pins the container to specific cores (docker --cpuset-cpus). On GB10 the
# high cores 5-9,15-19 are the Cortex-X5 performance cluster; the SGLang sibling
# recipe (aphex3k/Qwen3.8-27B-on-DGX-Spark) pinned its process there and kept the
# numbers in the table they publish. Empty = the container sees all 20 cores.
CPU_ARGS=()
[ -n "$CPUSET" ] && CPU_ARGS=(--cpuset-cpus "$CPUSET")

# MAMBA_SSM_DTYPE sets --mamba-ssm-cache-dtype for the GDN (mamba-style) recurrent
# state pool. vLLM defaults to float32; bfloat16 halves that pool — on the 27B
# sibling model 15.6 GB instead of 30.9 GB at pool 80, which is what frees the
# headroom to raise SEQS. Empty = let vLLM pick its default; vLLM rejects a
# value it does not know at startup (the boot check below reports it).
SSM_ARGS=()
[ -n "$MAMBA_SSM_DTYPE" ] && SSM_ARGS=(--mamba-ssm-cache-dtype "$MAMBA_SSM_DTYPE")

DETENV=(); [ "$DET_TOPK" = 1 ] && DETENV=(-e VLLM_QSA_DET_TOPK=1 -e VLLM_QSA_DET_LIB=/opt/llm/kernel-det/_C_det.so)
# VLLM_MTP_DRAFT_VOCAB prunes the MTP head's vocabulary. Under DRAFT_MODEL there is no MTP
# head, and DFlash2 requires the FULL verifier vocabulary (pruned draft vocabularies are
# rejected), so the prune is skipped entirely for the dflash path regardless of DRAFT_VOCAB.
if [ -n "$DRAFT_MODEL" ]; then
  case "$DRAFT_VOCAB" in 0|"") ;; *) echo ">> note: DRAFT_VOCAB=$DRAFT_VOCAB is an MTP-head setting, not applied to the dflash draft (DFlash2 needs the full verifier vocabulary)." ;; esac
else
  case "$DRAFT_VOCAB" in
    0|"") ;;
    1) DETENV+=(-e VLLM_MTP_DRAFT_VOCAB=/opt/llm/draft_vocab_65536.npy) ;;
    *) DETENV+=(-e VLLM_MTP_DRAFT_VOCAB="$DRAFT_VOCAB") ;;
  esac
fi
DETENV+=(-e VLLM_PLE_MMAP_MADVISE="$MADVISE")
# The module reads this with a silent fallback to 512 on anything unparsable, so refuse a bad value here.
case "$FAST_ROWS" in ''|*[!0-9]*) echo "!! FAST_ROWS must be a non-negative integer (0 = thread pool for every gather, 512 = old inline path)"; exit 1 ;; esac
DETENV+=(-e VLLM_PLE_MMAP_FAST_ROWS="$FAST_ROWS")
# LOG_REQUESTS=1: vLLM's request logger writes the outputs at INFO but the prompts at DEBUG, and
# tools/vllm_watch.py reads both. So DEBUG goes to that one logger, through a logging config, and
# everything else stays at INFO. A global VLLM_LOGGING_LEVEL=DEBUG floods the log and, on v0.30,
# makes the op dispatcher (vllm/ir/op.py) format tensors during the drafter's CUDA-graph capture,
# which invalidates it and kills the engine at boot (issue #47).
LOGARGS=(); LOG_MNT=()
if [ "$LOG_REQUESTS" = 1 ]; then
  LOGCFG_HOST=""
  for d in "$HF_CACHE/qwen38-flash-dgx" "${XDG_CACHE_HOME:-$HOME/.cache}/qwen38-flash-dgx" "$SERVE_ROOT/.cache"; do
    if mkdir -p "$d" 2>/dev/null && [ -w "$d" ]; then LOGCFG_HOST="$d/vllm-logging-requests.json"; break; fi
  done
  if [ -z "$LOGCFG_HOST" ] || ! cat > "$LOGCFG_HOST" 2>/dev/null <<'JSON'
{
  "version": 1,
  "disable_existing_loggers": false,
  "formatters": {
    "vllm": {
      "class": "vllm.logging_utils.NewLineFormatter",
      "datefmt": "%m-%d %H:%M:%S",
      "format": "%(levelname)s %(asctime)s [%(fileinfo)s:%(lineno)d] %(message)s"
    }
  },
  "handlers": {
    "vllm": {"class": "logging.StreamHandler", "formatter": "vllm", "level": "DEBUG", "stream": "ext://sys.stdout"}
  },
  "loggers": {
    "vllm": {"handlers": ["vllm"], "level": "INFO", "propagate": false},
    "vllm.entrypoints.serve.utils.request_logger": {"level": "DEBUG"}
  }
}
JSON
  then
    echo "!! LOG_REQUESTS: no writable place for the logging config (tried $HF_CACHE/qwen38-flash-dgx, ${XDG_CACHE_HOME:-$HOME/.cache}/qwen38-flash-dgx and $SERVE_ROOT/.cache)"; exit 1
  fi
  DETENV+=(-e VLLM_LOGGING_CONFIG_PATH=/qwen38/logging.json)
  LOG_MNT=(-v "$LOGCFG_HOST:/qwen38/logging.json:ro")
  LOGARGS=(--enable-log-requests --enable-log-outputs)
fi
PC_ARG=--no-enable-prefix-caching
[ "$PREFIX_CACHE" = 1 ] && PC_ARG=--enable-prefix-caching

# PROM_MULTIPROC=1 (opt-in): the vllm:ple_mmap_* counters (src/vllm_ple_mmap.py) live in the
# EngineCore process. vLLM only puts prometheus_client into multiprocess mode for
# api_server_count > 1, so with the single API server used here they would sit in
# EngineCore's private registry and never reach /metrics. Setting
# PROMETHEUS_MULTIPROC_DIR here makes /metrics aggregate every vLLM process; the tmpfs
# is fresh per container, so no stale per-process files survive a restart.
# Measured against a single-process /metrics: vLLM's own series keep their names and
# labels, with no per-process pid label. What is lost: the *_created samples, and the
# default process_*/python_* collectors (process_start_time_seconds, process_resident_memory_bytes,
# process_cpu_seconds_total, python_gc_*, python_info), because vLLM serves a fresh registry holding
# only the multiprocess collector. vllm:ple_mmap_engine_start_time_seconds stands in as a restart
# marker (issue #36). That is why it is off by default: it changes what existing dashboards see.
PROM_ARGS=(); [ "$PROM_MULTIPROC" = 1 ] && PROM_ARGS=(--tmpfs /tmp/vllm-prometheus:rw,size=256m -e PROMETHEUS_MULTIPROC_DIR=/tmp/vllm-prometheus)
# vllm and flashinfer are keyed by a hash of the model and the engine config, so one set is
# safe to share across profiles: a different recipe lands in a different entry. Triton keys
# each kernel by its source, constants and backend; the CUDA driver's PTX JIT cache
# (/root/.nv) by PTX and driver version. Without these two, init engine JIT-compiles ~140
# Triton kernels and the vision tower's sm80 PTX on every boot (~26 s, see README).
CACHE_MNT=()
case "$COMPILE_CACHE" in
  "") ;;
  /*) CACHE_MNT=(-v "$COMPILE_CACHE/vllm:/root/.cache/vllm"
                -v "$COMPILE_CACHE/flashinfer:/root/.cache/flashinfer"
                -v "$COMPILE_CACHE/triton:/root/.triton"
                -v "$COMPILE_CACHE/nv:/root/.nv") ;;
  *)  CACHE_MNT=(-v "${COMPILE_CACHE}-vllm:/root/.cache/vllm"
                -v "${COMPILE_CACHE}-flashinfer:/root/.cache/flashinfer"
                -v "${COMPILE_CACHE}-triton:/root/.triton"
                -v "${COMPILE_CACHE}-nv:/root/.nv") ;;
esac

ALLOCATOR_ENV=()
if [ -n "${PYTORCH_ALLOC_CONF:-}" ]; then
  ALLOCATOR_ENV=(-e "PYTORCH_ALLOC_CONF=$PYTORCH_ALLOC_CONF")
fi

AUTOTUNE_ARGS=(--no-enable-flashinfer-autotune)
[ "$FLASHINFER_AUTOTUNE" = 1 ] && AUTOTUNE_ARGS=()

EXTREME_ENV=()
EXTREME_ARGS=()
[ "${PLE_CACHE_MB:-0}" != 0 ] && EXTREME_ENV+=(-e "VLLM_PLE_MMAP_CACHE_MB=$PLE_CACHE_MB")
[ "$B12X_MOE_A16" = 1 ] && EXTREME_ENV+=(-e VLLM_B12X_MOE_FP4_FORCE_A16=1)
[ -n "$TARGET_LM_HEAD_QUANT" ] && EXTREME_ENV+=(-e "VLLM_TARGET_LM_HEAD_QUANT=$TARGET_LM_HEAD_QUANT")
[ -n "$HC_QUANT" ] && EXTREME_ENV+=(-e "VLLM_HC_QUANT=$HC_QUANT")
[ -n "$MTP_DENSE_QUANT" ] && EXTREME_ENV+=(-e "VLLM_MTP_DENSE_QUANT=$MTP_DENSE_QUANT")
[ -n "$SIDE_EXTRA_QUANT" ] && EXTREME_ENV+=(-e "VLLM_SIDE_EXTRA_QUANT=$SIDE_EXTRA_QUANT")
[ "$SIDE_FP8_TO_NVFP4" = 1 ] && EXTREME_ENV+=(-e VLLM_SIDE_FP8_TO_NVFP4=1)
[ -n "$SIDE_NVFP4_SKIP_SUBSTRS" ] && EXTREME_ENV+=(-e "VLLM_SIDE_NVFP4_SKIP_SUBSTRS=$SIDE_NVFP4_SKIP_SUBSTRS")
[ "$FP8_HYBRID_DISPATCH" = 1 ] && EXTREME_ENV+=(-e VLLM_FP8_HYBRID_DISPATCH=1)
[ -n "$FP8_B12X_MAX_M" ] && EXTREME_ENV+=(-e "VLLM_FP8_B12X_MAX_M=$FP8_B12X_MAX_M")
[ "$EMBED_FP8" = 1 ] && EXTREME_ENV+=(-e VLLM_EMBED_FP8=1)
[ "${MOE_TOPK_OVERRIDE:-0}" != 0 ] && EXTREME_ENV+=(-e "VLLM_MOE_TOPK_OVERRIDE=$MOE_TOPK_OVERRIDE")
[ -n "$BREAKABLE_CUDAGRAPH" ] && EXTREME_ENV+=(-e "VLLM_USE_BREAKABLE_CUDAGRAPH=$BREAKABLE_CUDAGRAPH")
[ -n "$MOE_BACKEND" ] && EXTREME_ARGS+=(--moe-backend "$MOE_BACKEND")
[ -n "$LINEAR_BACKEND" ] && EXTREME_ARGS+=(--linear-backend "$LINEAR_BACKEND")
[ -n "$KERNEL_CONFIG" ] && EXTREME_ARGS+=(--kernel-config "$KERNEL_CONFIG")
[ "$LANGUAGE_MODEL_ONLY" = 1 ] && EXTREME_ARGS+=(--language-model-only)

docker rm -f "$NAME" >/dev/null 2>&1 || true
# If docker run itself fails (port already bound, ...) do not leave a Created container behind.
trap 'rc=$?; [ $rc -ne 0 ] && docker rm -f "$NAME" >/dev/null 2>&1; exit $rc' EXIT
# shellcheck disable=SC2086
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host --shm-size 16g -p "${PORT}:8000" \
  "${CPU_ARGS[@]}" \
  -v "$HF_CACHE:/hf" -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  "${PROM_ARGS[@]}" \
  "${ALLOCATOR_ENV[@]}" \
  "${CACHE_MNT[@]}" "${TEMPLATE_MNT[@]}" "${LOG_MNT[@]}" \
  -e VLLM_PLE_MMAP=1 -e VLLM_PLE_MMAP_WORKERS="${WORKERS:-32}" -e VLLM_PLE_MMAP_PREWARM="$PREWARM" \
  -e VLLM_PLE_MMAP_PREFETCH="$PLE_PREFETCH" \
  -e VLLM_QSA_EXACT_TOPK="$EXACT_TOPK" "${DETENV[@]}" \
  -e VLLM_USE_FLASHINFER_SAMPLER=1 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN="$ALLOW_LONG" \
  "${HYBRID_ENV[@]}" "${DRAFT_ENV[@]}" "${EXTREME_ENV[@]}" \
  "${DOCKER_ARGS[@]}" "${SPLIT_ENV[@]}" \
  "$IMAGE" \
  "$SNAP_IN" --served-model-name "$SERVED_MODEL_NAME" \
    --host 0.0.0.0 --port 8000 --load-format safetensors \
    --max-model-len "$CTX" --max-num-seqs "$SEQS" --gpu-memory-utilization "$GPU_MEM" \
    $PC_ARG --enable-prompt-tokens-details --enable-chunked-prefill --max-num-batched-tokens "$BATCH_TOKENS" \
    $CC \
    "${AUTOTUNE_ARGS[@]}" "${EXTREME_ARGS[@]}" \
    --kv-cache-dtype "$KV_DTYPE" ${KV_CACHE_MEM:+--kv-cache-memory-bytes "$KV_CACHE_MEM"} \
    "${SSM_ARGS[@]}" \
    "${OVR_ARGS[@]}" "${LOGARGS[@]}" $EXTRA \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    "${TEMPLATE_ARGS[@]}" "${SPEC[@]}"

# Fail loudly instead of printing a success line over a dead container: give vLLM a few
# seconds to parse its arguments, then check the state (the status word only — the string
# also carries the exit code and the OOM flag for the message).
sleep 8
STATE="$(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' "$NAME" 2>/dev/null || echo 'missing')"
case "$STATE" in
  running*) ;;
  *)
    echo "!! $NAME is not running ($STATE) - last log lines:"
    docker logs --tail 25 "$NAME" 2>&1 | sed 's/^/   /'
    echo "   (bad flag in EXTRA, port ${PORT} in use, or the image is missing?)"
    exit 1
    ;;
esac

echo ">> $NAME starting on :$PORT (model '$SERVED_MODEL_NAME', mode=$MODE, ctx $CTX, yarn=$YARN, mtp=$MTP${DRAFT_MODEL:+, draft_model=$DRAFT_MODEL tokens=$DRAFT_TOKENS}, seqs=$SEQS, prefix_cache=$PREFIX_CACHE, split_prefill=${SPLIT_PREFILL:-0}, det_topk=$DET_TOPK, exact_topk=$EXACT_TOPK, draft_vocab=$DRAFT_VOCAB, madvise=$MADVISE, fast_rows=$FAST_ROWS, effort_alias=$EFFORT_ALIAS_STATE${CPUSET:+, cpuset=$CPUSET}${MAMBA_SSM_DTYPE:+, ssm_dtype=$MAMBA_SSM_DTYPE}${COMPILE_CACHE:+, compile_cache=$COMPILE_CACHE})"
echo ">> first boot loads ~75 GiB of weights (~3-4 min). Follow:  docker logs -f $NAME"
echo ">> ready when the log says 'Application startup complete'. Then: scripts/smoke-test.sh"
