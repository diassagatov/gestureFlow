"""Read individual files from a remote ZIP archive without downloading all of it.

HaGRID ships each gesture class as a single ~40 GB zip. The server supports
HTTP Range requests, so we expose the remote file as a seekable read-only
stream and let :mod:`zipfile` fetch only the central directory and the
members we actually need.
"""
from __future__ import annotations

import io
import time

import requests


class HttpRangeFile(io.RawIOBase):
    """Seekable, read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, session: requests.Session | None = None,
                 retries: int = 5, timeout: float = 60.0):
        self.url = url
        self.session = session or requests.Session()
        self.retries = retries
        self.timeout = timeout
        head = self.session.head(url, timeout=timeout, allow_redirects=True)
        head.raise_for_status()
        if head.headers.get("Accept-Ranges", "bytes") == "none":
            raise OSError(f"Server does not support range requests: {url}")
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.bytes_downloaded = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                     timeout=self.timeout)
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                data = r.content
                if r.status_code == 200:  # server ignored the range
                    data = data[start:end + 1]
                self.bytes_downloaded += len(data)
                return data
            except requests.RequestException as e:  # pragma: no cover - network
                last_err = e
                time.sleep(2 ** attempt)
        raise OSError(f"range fetch failed after {self.retries} attempts") from last_err

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.pos + n, self.size) - 1
        data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)
