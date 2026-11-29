"""Run the model-free source guard and scanner regressions on any CPU host."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    fixture = root.parent / 'fixtures/stripped_eos/token_id_scanner_v033.py'
    spec = importlib.util.spec_from_file_location('apply_eos_patch', repo / 'src/parser_eos/apply_patch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='eos-scanner-qa-') as tmp:
        target = Path(tmp) / 'scanner.py'
        shutil.copyfile(fixture, target)
        module.apply(target)
        env = dict(os.environ, VLLM_SCANNER_SOURCE=str(target), VLLM_SCANNER_BASELINE=str(fixture))
        return subprocess.run([sys.executable, '-m', 'pytest', '-q',
                               str(root / 'test_scanner.py'), str(root / 'test_apply.py')], env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
