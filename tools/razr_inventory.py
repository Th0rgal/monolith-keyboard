#!/usr/bin/env python3
"""Read-only C0 evidence. Print only package hashes and aggregate process metadata."""

import json
import re
import shlex
import subprocess
import sys

PACKAGE = 'md.th0rgal.monolithkeyboard'
MODEL = 'files/monolith-bilingual-fr-en.gguf'


def shell(*args):
    result = subprocess.run(['adb', 'shell', shlex.join(args)], capture_output=True,
                            text=True, timeout=30)
    return result.stdout.strip() if result.returncode == 0 else ''


def digest(output):
    match = re.fullmatch(r'([0-9a-f]{64})\s+[^\n]+', output)
    return match.group(1) if match else None


def inventory():
    paths = shell('pm', 'path', PACKAGE).splitlines()
    if not paths or not all(path.startswith('package:/') and path.endswith('.apk') for path in paths):
        raise ValueError('No unambiguous package inventory. Check the ADB connection and installation.')
    hashes = [digest(shell('sha256sum', path.removeprefix('package:'))) for path in paths]
    if None in hashes:
        raise ValueError('Could not hash all installed APKs.')
    report = {'apk_sha256': sorted(hashes), 'stored_gguf_sha256': None,
              'mapping': 'unverified', 'process_rss_kib': None}
    pid = shell('pidof', PACKAGE)
    if not re.fullmatch('[1-9][0-9]*', pid):
        return report
    rss = shell('ps', '-p', pid, '-o', 'RSS=')
    if rss.isdecimal():
        report['process_rss_kib'] = int(rss)
    prefix = ('run-as', PACKAGE)
    identity = shell(*prefix, 'stat', '-c', '%i:%s:%Y', MODEL)
    if not re.fullmatch(r'[0-9]+:[0-9]+:[0-9]+', identity):
        return report
    checksum = digest(shell(*prefix, 'sha256sum', MODEL))
    pattern = rf' {identity.split(":")[0]} +/data/(user/[0-9]+|data)/{re.escape(PACKAGE)}/{re.escape(MODEL)}$'
    mapped = shell(*prefix, 'grep', '-Ec', pattern, f'/proc/{pid}/maps')
    if checksum and identity == shell(*prefix, 'stat', '-c', '%i:%s:%Y', MODEL):
        report['stored_gguf_sha256'] = checksum
        if mapped.isdecimal() and int(mapped) > 0 and shell('pidof', PACKAGE) == pid:
            report['mapping'] = 'matching_path_and_inode_observed'
    return report


if __name__ == '__main__':
    try:
        print(json.dumps(inventory(), indent=2))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        sys.exit('Inventory unavailable. Check adb, device authorization and package installation.')
