"""Offline, single-writer rehearsal. No deployment target is accepted."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile

C0 = Path(__file__).resolve().parents[1]
# Trusted pins independent of the copied manifests.
PRIOR = {
    'summary.txt': '7f0222d5b858d6002379b43a399c997928c52dbd433fdff1eb9caef400d77422',
    'evidence.tar.gz': 'd921f665ed097efca0377b8c52c415a5def56cb87dac92939caf20b7587b4a9d',
}
CURRENT = {
    'summary.txt': '6b630375781967c85c03dbb402a084347cde45247a48ee45b86d221ff26a2d52',
    'spark-evidence.tar.gz': '015cfcc666930ec015143e2de6e69ee25995caea571d5c44a802412f4789f2a8',
}


def manifest(pins):
    return ''.join(f'{digest}  {name}\n' for name, digest in pins.items()).encode()


def identity(pins):
    return sha256(manifest(pins)).hexdigest()


def verify(directory, pins):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('missing or indirect bundle')
    if {p.name for p in directory.iterdir()} != set(pins) | {'SHA256SUMS'}:
        raise ValueError('unexpected bundle contents')
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError('expected regular file')
        data = path.read_bytes()
        if path.name == 'SHA256SUMS':
            if data != manifest(pins):
                raise ValueError('manifest mismatch')
        elif sha256(data).hexdigest() != pins[path.name]:
            raise ValueError(f'bad digest for {path.name}')


class Rehearsal:
    def __init__(self):
        self.scratch = tempfile.TemporaryDirectory(prefix='c0-rehearsal-')
        self.root = Path(self.scratch.name)
        self.pointer = self.root / 'current'

    def stage(self, pins):
        if pins not in (CURRENT, PRIOR):
            raise ValueError("unknown fixture")
        destination = self.root / identity(pins)
        if destination.exists() or destination.is_symlink():
            verify(destination, pins)
            return
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            work = Path(tmp)
            if pins == CURRENT:
                shutil.copyfile(C0 / 'SHA256SUMS', work / 'SHA256SUMS')
                source = C0
            else:
                (work / 'SHA256SUMS').write_bytes(manifest(PRIOR))
                source = C0.parent
            for name in pins:
                shutil.copyfile(source / name, work / name)
            verify(work, pins)
            for path in work.iterdir():
                path.chmod(0o444)
            work.chmod(0o555)
            work.rename(destination)

    def check_pointer(self, expected):
        if expected is None:
            if self.pointer.exists() or self.pointer.is_symlink():
                raise ValueError('expected no selection')
        else:
            if not self.pointer.is_symlink() or os.readlink(self.pointer) != identity(expected):
                raise ValueError('unexpected selection')

    def check(self, expected):
        self.check_pointer(expected)
        if expected is not None:
            verify(self.root / identity(expected), expected)

    def switch(self, expected, target):
        # Even if the active payload was damaged, allow rollback from its exact pointer.
        self.check_pointer(expected)
        if target is None:
            self.pointer.unlink()
        else:
            verify(self.root / identity(target), target)
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                pending = Path(tmp) / 'pending'
                pending.symlink_to(identity(target))
                os.replace(pending, self.pointer)
        self.check(target)


def main():
    run = Rehearsal()
    with run.scratch:
        run.stage(CURRENT)
        run.switch(None, CURRENT)
        run.switch(CURRENT, None)
        print('First install rolled back to no selection. C0:', identity(CURRENT))
        run.stage(PRIOR)
        run.switch(None, PRIOR)
        run.switch(PRIOR, CURRENT)
        run.switch(CURRENT, PRIOR)
        print('Verified prior selection restored:', identity(PRIOR))


if __name__ == '__main__':
    main()
