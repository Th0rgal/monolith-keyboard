"""Offline local CI for an exact, trusted C0 commit. No ADB or deployment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[5]
C0 = Path(__file__).resolve().parent.relative_to(ROOT)
BASE = 'b9490dddd382618a31e178bb8b5284f249c9be31'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args, cwd=ROOT):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def check_apk(apk, directory):
    record = json.loads((directory / 'razr/receipt.json').read_bytes())
    require(hashlib.sha256(apk.read_bytes()).hexdigest() == record['installed_apk_sha256'],
            'installed APK mismatch')
    with zipfile.ZipFile(apk) as archive:
        require(not any(k.lower().endswith('.gguf') for k in archive.namelist()), 'unexpected model')
        for name, digest in record['components_sha256'].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, name)
    print('Retained APK and packaged components matched.')


def jvm(source):
    # The wrapper may fetch a distribution before Gradle sees --offline.
    gradle = os.environ.get('GRADLE', 'gradle')
    version = subprocess.check_output([gradle, '--offline', '--version'], text=True)
    require('Gradle 8.11.1' in version.splitlines(), 'expected an installed Gradle 8.11.1')
    args = [gradle, '--offline', '--no-daemon', '--max-workers=2', '-Pandroid.builder.sdkDownload=false']
    if os.environ.get('AAPT2'):
        args.append('-Pandroid.aapt2FromMavenOverride=' + str(Path(os.environ['AAPT2']).resolve()))
    android = source / 'android'
    subprocess.run([*args, ':app:testDebugUnitTest'], cwd=android, check=True)
    results = android / 'app/build/test-results/testDebugUnitTest'
    suites = {}
    for xml in results.glob('TEST-*.xml'):
        suite = ET.parse(xml).getroot()
        name = suite.attrib['name'].split('.')[-1]
        require(all(int(suite.attrib[key]) == 0 for key in ('failures', 'errors', 'skipped')), name)
        suites[name] = int(suite.attrib['tests'])
    require(suites == {'InputFieldPolicyTest': 4, 'PrivacyGuardTest': 3}, 'unexpected C0 JVM coverage')
    print('JVM suites:', suites)


def run(source, rev, args):
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
    subprocess.run(['git', 'clone', '--quiet', '--no-hardlinks', '--no-checkout', ROOT, source],
                   env=env, check=True)
    subprocess.run(['git', 'checkout', '--quiet', '--detach', rev], cwd=source, env=env, check=True)
    require(git('rev-parse', 'HEAD', cwd=source) == rev, 'checkout mismatch')
    directory = source / C0
    py = [sys.executable, '-B']
    subprocess.run(['sh', directory / 'check.sh'], cwd=source, check=True)
    subprocess.run([*py, directory / 'lexicon.py'], cwd=source, check=True)
    history = directory / 'razr/history'
    output = subprocess.check_output([*py, history / 'check.py'], cwd=source, text=True)
    # Compare every result line. Line 5 is the recorded compiler and architecture.
    actual = output.splitlines()
    expected = (history / 'results.txt').read_text().splitlines()
    require(actual[:4] == expected[:4] and actual[5:] == expected[5:], 'historical replay drift')
    print('Historical comparison matched:', actual[4])
    if args.v1:
        weights = directory / 'weights'
        data = subprocess.check_output([*py, weights / 'audit.py', args.v1, args.v2], cwd=source)
        require(data == (weights / 'receipt.json').read_bytes(), 'model receipt drift')
        print('Materialized payload audit matched.')
    else:
        print('Payload replay omitted. Pointer checks are not payload checks.')
    if args.apk:
        check_apk(args.apk, directory)
    else:
        print('Retained APK replay omitted.')
    if args.jvm:
        jvm(source)
    else:
        print('Android JVM checks omitted.')
    require(not git('status', '--porcelain', '--untracked-files=no', cwd=source), 'source tree changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sha', help='full SHA-1 of this checkout HEAD')
    parser.add_argument('--jvm', action='store_true', help='requires populated offline SDK and Gradle cache')
    parser.add_argument('--apk', type=Path, help='retained original APK, no device required')
    parser.add_argument('--v1', type=Path, help='local lm-v1 files')
    parser.add_argument('--v2', type=Path, help='materialized V2 run')
    args = parser.parse_args()
    require(bool(args.v1) == bool(args.v2), 'provide both weight directories')
    if args.v1:
        args.v1, args.v2 = args.v1.resolve(), args.v2.resolve()
    rev = git('rev-parse', 'HEAD')
    require(args.sha == rev, 'HEAD mismatch')
    require(not git('status', '--porcelain'), 'run from a clean checkout')
    require(git('merge-base', rev, BASE) == BASE, 'unexpected ancestry')
    for name in git('diff', '--no-renames', '--name-only', BASE, rev).splitlines():
        require(name in ('ROADMAP.md', 'tools/razr_inventory.py') or name.startswith(str(C0) + '/'),
                'outside C0 scope: ' + name)
    git('diff', '--check', BASE, rev)
    print('Testing C0 commit', rev, flush=True)
    with tempfile.TemporaryDirectory(prefix='monolith-c0-') as tmp:
        run(Path(tmp) / 'source', rev, args)
    require(git('rev-parse', 'HEAD') == rev, 'HEAD changed during run')
    print('Local checks passed for', rev, '— physical evidence and independent review are separate.')


if __name__ == '__main__':
    main()
