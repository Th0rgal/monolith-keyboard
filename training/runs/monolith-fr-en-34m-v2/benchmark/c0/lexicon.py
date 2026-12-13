"""Rebuild only the native C0 lexicon tests, with no neural library or model."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT / 'engine/src'


def main():
    compiler = os.environ.get('CXX', 'c++')
    units = ['autocorrect_engine.cpp', 'lexicon.cpp', 'llama_reranker.cpp', 'spatial_model.cpp']
    print(subprocess.check_output([compiler, '--version'], text=True).splitlines()[0])
    # The historical reranker translation unit provides the disabled stub when
    # MONOLITH_WITH_LLAMA is undefined. No third-party includes or linker flags.
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / 'lexicon'
        subprocess.run([compiler, '-std=c++17', '-O3', '-I', SRC,
                        ROOT / 'engine/tests/engine_test.cpp',
                        *(SRC / name for name in units), '-o', binary], check=True)
        run = subprocess.run([binary, ROOT / 'android/app/src/main/assets/monolith_lexicon.bin'],
                             cwd=work, text=True, stdout=subprocess.PIPE)
        print(run.stdout, end='')
        run.check_returncode()
        if (run.stdout.count('[PASS]') != 53 or '[FAIL]' in run.stdout
                or not run.stdout.rstrip().endswith('ALL 53 ENGINE TESTS PASSED!')):
            raise ValueError('lexicon result changed')


if __name__ == '__main__':
    main()
