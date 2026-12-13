from pathlib import Path
import unittest
from unittest.mock import patch

from rehearsal import C0, CURRENT, PRIOR, Rehearsal, identity, verify


class TestRehearsal(unittest.TestCase):
    def setUp(self):
        self.runbook = Rehearsal()
        self.addCleanup(self.runbook.scratch.cleanup)

    def test_initial_install_and_removal(self):
        r = self.runbook
        r.stage(CURRENT)
        r.switch(None, CURRENT)
        self.assertEqual((r.pointer / 'SHA256SUMS').read_bytes(), (C0 / 'SHA256SUMS').read_bytes())
        r.switch(CURRENT, None)
        r.check(None)
        verify(r.root / identity(CURRENT), CURRENT)

    def test_prior_restored_without_rewriting(self):
        r = self.runbook
        r.stage(PRIOR)
        r.switch(None, PRIOR)
        original = (r.pointer / 'evidence.tar.gz').stat()
        r.stage(CURRENT)
        r.switch(PRIOR, CURRENT)
        r.stage(PRIOR)
        r.switch(CURRENT, PRIOR)
        r.check(PRIOR)
        self.assertEqual(original.st_ino, (r.pointer / 'evidence.tar.gz').stat().st_ino)

    def test_interrupted_or_truncated_copy(self):
        r = self.runbook
        r.stage(PRIOR)
        r.switch(None, PRIOR)
        for interrupted in (True, False):
            def partial(src, dst):
                Path(dst).write_bytes(Path(src).read_bytes()[:20])
                if interrupted:
                    raise InterruptedError()
            with patch('rehearsal.shutil.copyfile', side_effect=partial):
                with self.assertRaises(InterruptedError if interrupted else ValueError):
                    r.stage(CURRENT)
            r.check(PRIOR)
            self.assertEqual({p.name for p in r.root.iterdir()}, {'current', identity(PRIOR)})

    def test_interrupted_pointer_swap(self):
        r = self.runbook
        r.stage(PRIOR)
        r.stage(CURRENT)
        r.switch(None, PRIOR)
        with patch('rehearsal.os.replace', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                r.switch(PRIOR, CURRENT)
        r.check(PRIOR)

    def test_corrupt_prior_blocks_rollback_and_restage(self):
        r = self.runbook
        r.stage(PRIOR)
        r.stage(CURRENT)
        r.switch(None, CURRENT)
        archive = r.root / identity(PRIOR) / 'evidence.tar.gz'
        archive.chmod(0o600)
        archive.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            r.switch(CURRENT, PRIOR)
        with self.assertRaises(ValueError):
            r.stage(PRIOR)
        r.check(CURRENT)

    def test_corrupt_active_manifest_allows_recovery(self):
        r = self.runbook
        r.stage(PRIOR)
        r.stage(CURRENT)
        r.switch(None, CURRENT)
        sums = r.pointer / 'SHA256SUMS'
        sums.chmod(0o600)
        sums.write_bytes(b'')
        with self.assertRaises(ValueError):
            r.check(CURRENT)
        r.switch(CURRENT, PRIOR)
        r.check(PRIOR)

    def test_stale_removal_rejected(self):
        r = self.runbook
        r.stage(PRIOR)
        r.switch(None, PRIOR)
        with self.assertRaises(ValueError):
            r.switch(CURRENT, None)
        r.check(PRIOR)
