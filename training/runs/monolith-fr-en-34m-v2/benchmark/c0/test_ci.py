"""Offline negative controls for exact-revision testing."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ci


class PipelineTests(unittest.TestCase):
    def test_wrong_head(self):
        with patch.object(ci.sys, 'argv', ['ci.py', '0'*40]), patch.object(ci, 'run') as run:
            with patch.object(ci, 'git', return_value='1'*40):
                with self.assertRaisesRegex(ValueError, 'HEAD mismatch'):
                    ci.main()
            run.assert_not_called()

    def test_wrong_apk(self):
        with tempfile.TemporaryDirectory() as d:
            apk = Path(d) / 'base.apk'
            apk.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'APK mismatch'):
                ci.check_apk(apk, ci.ROOT / ci.C0)

    def test_wrong_gradle(self):
        with patch.object(ci.subprocess, 'check_output', return_value='Gradle 8.11.0'), \
             patch.object(ci.subprocess, 'run') as build:
            with self.assertRaisesRegex(ValueError, 'installed Gradle'):
                ci.jvm(ci.ROOT)
            build.assert_not_called()
