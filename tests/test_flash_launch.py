#!/usr/bin/env python3
"""Launch/setup regressions for #63/#64; synthetic cache and Docker, no GPU needed."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="flash-launch-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "cache"
        self.log = self.root / "docker.jsonl"
        self.cap = self.root / "capability"
        self.cap.write_text("1")
        self.split_cap = self.root / "split-capability"
        self.split_cap.write_text("opt-in-v1")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        docker = self.bin / "docker"
        docker.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a") as f:
    f.write(json.dumps(args) + "\\n")
cap = Path(os.environ["FAKE_CAP"])
if args[:2] == ["image", "inspect"]:
    if "-f" in args:
        label = args[args.index("-f") + 1]
        print(Path(os.environ["FAKE_SPLIT_CAP"]).read_text() if "dgx.prefix-boundaries" in label
              else cap.read_text() if "qwen38.dflash" in label else "v0.33")
elif args[0] == "build":
    cap.write_text("1")
    Path(os.environ["FAKE_SPLIT_CAP"]).write_text("opt-in-v1")
elif args[0] == "inspect":
    print("running exit=0 oom=false" if "exit=" in args[2] else "running")
elif args[0] == "info":
    print("nvidia")
elif args[0] == "version":
    print("test")
elif args[0] in ("ps", "rm", "run", "logs"):
    pass
else:
    raise SystemExit("Unexpected Docker command: " + repr(args))
''')
        docker.chmod(0o755)
        for name, body in [("sleep", "exit 0"), ("nvidia-smi", "echo GB10")]:
            p = self.bin / name
            p.write_text("#!/bin/sh\n" + body + "\n")
            p.chmod(0o755)
        for model in ("nvidia/Qwen3.8-Flash-Next-NVFP4", "incoai/Qwen3.8-Flash-Next-DFlash2"):
            repo = self.cache / "hub" / ("models--" + model.replace("/", "--"))
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text("testrev")
            snap = repo / "snapshots/testrev"
            snap.mkdir(parents=True)
            files = {
                "config.json": {}, "generation_config.json": {},
                "tokenizer.json": {}, "tokenizer_config.json": {},
                "chat_template.jinja": {}, "preprocessor_config.json": {},
                "hf_quant_config.json": {},
                "model.safetensors.index.json": {"weight_map": {"weight": "model.safetensors"}},
                "model.safetensors": {}, ".prepared": {},
            }
            for d in (snap, snap.with_name("testrev-fp8hybrid")):
                d.mkdir(exist_ok=True)
                for name, value in files.items():
                    (d / name).write_text(json.dumps(value))
        # Keep host overrides out of the fixture, including profile defaults.
        self.env = {k: os.environ[k] for k in ("HOME", "LANG") if k in os.environ}
        self.env.update({"PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                         "HF_CACHE": str(self.cache), "IMAGE": "test-image",
                         "XDG_STATE_HOME": str(self.root / "state"),
                         "FAKE_DOCKER_LOG": str(self.log), "FAKE_CAP": str(self.cap),
                         "FAKE_SPLIT_CAP": str(self.split_cap),
                         "EFFORT_ALIAS": "0", "DRY": "0"})

    def run_script(self, script, *args, **env):
        return subprocess.run(["bash", str(ROOT / script), *args],
                              env={**self.env, **env}, text=True, capture_output=True,
                              cwd=self.root, timeout=20)

    def calls(self):
        return [json.loads(s) for s in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_docker_options_reach_docker_not_vllm(self):
        r = self.run_script("flash", "serve", "default",
                            "DOCKER_EXTRA=-v /srv/certs:/certs:ro -e PRESENT=1",
                            "EXTRA=--ssl-certfile /certs/vllm.crt")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        image = args.index("test-image")
        self.assertIn("/srv/certs:/certs:ro", args[:image])
        self.assertIn("PRESENT=1", args[:image])
        self.assertNotIn("PRESENT=1", args[image:])
        self.assertIn("--ssl-certfile", args[image:])

    def test_dry_run_shows_override_and_starts_nothing(self):
        r = self.run_script("flash", "serve", "default", "DOCKER_EXTRA=-e PRESENT=1", DRY="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DOCKER_EXTRA=-e PRESENT=1", r.stdout)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_serve_output_redacts_api_key(self):
        # #70: printed EXTRA / DOCKER_EXTRA must not leak --api-key, in normal and DRY runs,
        # whatever whitespace separates the flag from its value; docker still gets the real key.
        extra = "--api-key\tsk-TAB --max-num-seqs 2 --api-key=sk-EQ"
        docker_extra = "-e PRESENT=1 --api-key   sk-SPACES"
        for dry in ("0", "1"):
            with self.subTest(dry=dry):
                r = self.run_script("flash", "serve", "default", "EXTRA=" + extra,
                                    "DOCKER_EXTRA=" + docker_extra, DRY=dry)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                out = r.stdout + r.stderr
                for secret in ("sk-TAB", "sk-EQ", "sk-SPACES"):
                    self.assertNotIn(secret, out)
                self.assertIn("--max-num-seqs 2", out)
                self.assertIn("PRESENT=1", out)
        args = next(x for x in self.calls() if x[0] == "run")
        self.assertIn("sk-TAB", args)
        self.assertIn("--api-key=sk-EQ", args)

    def test_direct_serve_no_shell_or_glob_expansion(self):
        (self.root / "glob-match").touch()
        r = self.run_script("scripts/serve.sh", MODE="nvfp4", DRAFT_MODEL="",
                            DOCKER_EXTRA="-e LITERAL=*\n-e VALUE=$(touch_owned)")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        self.assertIn("LITERAL=*", args)
        self.assertIn("VALUE=$(touch_owned)", args)

    def test_previous_default_is_available_as_mtp_standard(self):
        r = self.run_script("flash", "serve", "mtp-standard")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 2, "max_model_len": 500000})
        self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "8192")

    def test_default_and_mtp_fast_use_native_draft_quantization(self):
        for profile in ((), ("default",), ("mtp-fast",)):
            with self.subTest(profile=profile):
                r = self.run_script("flash", "serve", *profile)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                args = [x for x in self.calls() if x[0] == "run"][-1]
                spec = json.loads(args[args.index("--speculative-config") + 1])
                self.assertEqual(spec, {
                    "method": "mtp", "num_speculative_tokens": 3, "max_model_len": 500000,
                })
                self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "16384")
                self.assertIn("VLLM_USE_V2_MODEL_RUNNER=1", args)
                self.assertIn("VLLM_MTP_DRAFT_VOCAB=/opt/llm/draft_vocab_65536.npy", args)
                self.assertIn("VLLM_MTP_DRAFT_VOCAB_QUANT=nvfp4", args)

    def test_same_base_missing_capability_rebuilds_once(self):
        self.cap.write_text("")
        for _ in range(2):
            r = self.run_script("flash", "setup", "dflash")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sum(x[0] == "build" for x in self.calls()), 1)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_default_setup_does_not_require_dflash(self):
        self.cap.write_text("")
        r = self.run_script("flash", "setup", "default")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(any(x[0] == "build" for x in self.calls()))

    def test_missing_capability_blocks_both_launch_paths_before_removal(self):
        self.cap.write_text("")
        for script, args in [("flash", ("serve", "dflash")), ("scripts/serve.sh", ())]:
            with self.subTest(script=script):
                r = self.run_script(script, *args, DRAFT_MODEL="incoai/Qwen3.8-Flash-Next-DFlash2")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("lacks DFlash support", r.stdout + r.stderr)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_capable_dflash_launch(self):
        r = self.run_script("flash", "serve", "dflash")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec["method"], "dflash")
        self.assertIn("VLLM_USE_V2_MODEL_RUNNER=1", args)

    def test_doctor_reports_missing_capability(self):
        self.cap.write_text("")
        r = self.run_script("flash", "doctor", "dflash")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("lacks the DFlash capability label", r.stdout)

    def test_prefix_profile_preserves_workaround_settings(self):
        r = self.run_script("flash", "serve", "prefix-cache-safe")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        self.assertIn("VLLM_DGX_SPLIT_PREFILL=1", args[:args.index("test-image")])
        self.assertIn("--enable-prefix-caching", args)
        self.assertEqual(args[args.index("-p") + 1], "127.0.0.1:18300:8000")
        self.assertEqual(args[args.index("--max-model-len") + 1], "262144")
        self.assertEqual(args[args.index("--kv-cache-memory-bytes") + 1], "13958643712")
        self.assertNotIn("--rope-scaling", args)
        self.assertEqual(json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"], 3)

    def test_prefix_profile_passes_explicit_500k_yarn_overrides(self):
        r = self.run_script("flash", "serve", "prefix-cache-safe", "CTX=500000", "YARN=1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        self.assertIn("VLLM_DGX_SPLIT_PREFILL=1", args[:args.index("test-image")])
        self.assertIn("--enable-prefix-caching", args)
        self.assertEqual(args[args.index("--max-model-len") + 1], "500000")
        self.assertEqual(json.loads(args[args.index("--speculative-config") + 1])["max_model_len"], 500000)
        rope = json.loads(args[args.index("--hf-overrides") + 1])["text_config"]["rope_parameters"]
        self.assertEqual(rope["rope_type"], "yarn")
        self.assertEqual(rope["factor"], 4.0)
        self.assertEqual(rope["original_max_position_embeddings"], 262144)

    def test_missing_prefix_patch_blocks_launch_before_container_removal(self):
        self.split_cap.write_text("")
        for script, args in [("flash", ("serve", "prefix-cache-safe")), ("scripts/serve.sh", ())]:
            with self.subTest(script=script):
                r = self.run_script(script, *args, SPLIT_PREFILL="1")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("lacks the prefix-boundary workaround", r.stdout + r.stderr)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_prefix_setup_rebuilds_image_missing_patch_once(self):
        self.split_cap.write_text("")
        for _ in range(2):
            r = self.run_script("flash", "setup", "prefix-cache-safe")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sum(x[0] == "build" for x in self.calls()), 1)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_default_does_not_enable_split_prefill(self):
        self.split_cap.write_text("")
        r = self.run_script("flash", "serve", "default")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        args = next(x for x in self.calls() if x[0] == "run")
        self.assertFalse(any(a.startswith("VLLM_DGX_SPLIT_PREFILL=") for a in args))

    def test_invalid_split_setting_stops_before_removal(self):
        r = self.run_script("flash", "serve", "prefix-cache-safe", SPLIT_PREFILL="yes")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SPLIT_PREFILL must be 0 or 1", r.stdout + r.stderr)
        self.assertFalse(any(x[0] in ("rm", "run") for x in self.calls()))

    def test_invalid_split_setting_stops_setup_before_build(self):
        for value in ("yes", "2"):
            with self.subTest(value=value):
                r = self.run_script("flash", "setup", "prefix-cache-safe", "SPLIT_PREFILL=" + value)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("SPLIT_PREFILL must be 0 or 1", r.stdout + r.stderr)
                self.assertFalse(any(x[0] in ("build", "rm", "run") for x in self.calls()))


if __name__ == "__main__":
    unittest.main()
