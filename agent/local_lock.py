"""Nonblocking process exclusion for a stable file on a local filesystem."""

from contextlib import contextmanager
import errno
import os


class FileLockUnavailable(RuntimeError):
    """The local lock could not be opened or acquired."""


class FileLockBusy(FileLockUnavailable):
    """Another handle currently holds the local lock."""


@contextmanager
def exclusive_file_lock(path):
    try:
        handle = path.open("a+b")
    except OSError as exc:
        raise FileLockUnavailable(f"Cannot open local lock file {path}") from exc
    with handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise FileLockBusy(f"Local lock is held: {path}") from exc
            raise FileLockUnavailable(f"Cannot acquire local lock file {path}") from exc
        yield
