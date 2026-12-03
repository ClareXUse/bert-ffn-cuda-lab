"""Open registered artifacts from shared parent directories during one snapshot."""

import errno
import os

from .evidence import EvidenceError, artifact_relative_path, inside


DIR_FD_SUPPORTED = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)
MAX_DIRECTORY_DEPTH = 24


class SnapshotArtifactReader:
    def __init__(self, root):
        self.root = root
        self.directories = []

    def open(self, relative, flags):
        logical = artifact_relative_path(relative)
        if not DIR_FD_SUPPORTED or not logical.parts or len(logical.parts) > MAX_DIRECTORY_DEPTH:
            return os.open(inside(self.root, relative), flags)
        try:
            return self._open_parts(logical.parts, flags)
        except PermissionError:
            if hasattr(os, "O_PATH"):
                raise
            # Some platforms require read permission to open a searchable directory handle.
            return os.open(inside(self.root, relative), flags)
        except OSError as exc:
            if exc.errno not in {errno.ELOOP, errno.ENOTDIR}:
                raise
            # Resolve registered links as before, then walk the checked target without following links.
            canonical = inside(self.root, relative).relative_to(self.root)
            if canonical.parts == logical.parts:
                raise
            if not canonical.parts or len(canonical.parts) > MAX_DIRECTORY_DEPTH:
                return os.open(inside(self.root, relative), flags)
            return self._open_parts(canonical.parts, flags)

    def _open_parts(self, parts, flags):
        directory_flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
        if not self.directories:
            self.directories.append((self.root, os.open(self.root, directory_flags)))
        shared = 1
        for (name, _), part in zip(self.directories[1:], parts[:-1]):
            if name != part:
                break
            shared += 1
        self._trim(shared, verify=True)
        for part in parts[shared - 1:-1]:
            parent = self.directories[-1][1]
            self.directories.append((part, os.open(part, directory_flags, dir_fd=parent)))
        return os.open(parts[-1], flags | os.O_NOFOLLOW, dir_fd=self.directories[-1][1])

    def _trim(self, size, *, verify):
        while len(self.directories) > size:
            name, fd = self.directories.pop()
            try:
                if verify:
                    parent = self.directories[-1][1] if self.directories else None
                    self._check_directory(name, fd, parent)
            finally:
                os.close(fd)

    def _check_directory(self, name, fd, parent):
        try:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            opened = os.fstat(fd)
            if os.path.samestat(current, opened):
                return
        except FileNotFoundError:
            pass
        raise EvidenceError("integrity_error", "An artifact directory changed during snapshot verification")

    def finish(self):
        self._trim(0, verify=True)

    def close(self):
        self._trim(0, verify=False)
