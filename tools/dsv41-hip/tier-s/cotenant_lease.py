"""Cooperative R9700 lease. Use one context per job, including model load.

    with lease(directory, 'worker', seconds=30) as renew:
        for batch in work:
            renew()  # before expiry for long jobs
            run(batch)

The caller chooses the horizon. No background thread can keep a stuck job busy.
"""
import fcntl
import os
import struct
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def lease(directory, name, *, seconds):
    if not name or '/' in name or '\0' in name or seconds <= 0:
        raise ValueError('expected a name and a positive lease duration')
    path = Path(directory) / f'{name}-{uuid.uuid4().hex}.lease'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o640)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)

        def renew():
            expiry = time.monotonic_ns() + int(seconds * 1_000_000_000)
            if os.pwrite(fd, struct.pack('<Q', expiry), 0) != 8:
                raise OSError('short lease write')

        renew()
        yield renew
    finally:
        try:
            path.unlink(missing_ok=True)
        finally:
            os.close(fd)
