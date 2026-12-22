"""Verified, resumable downloads for the standalone Windows setup. Standard library only."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from urllib.parse import urlsplit


def sha256(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def relative(name):
    path = PureWindowsPath(name)
    if not path.parts or path.anchor or not all(
        part not in ('.', '..') and not re.search(r'[\x00-\x1f<>:"|?*]|[. ]$', part)
        and not PureWindowsPath(part).is_reserved() for part in path.parts
    ):
        raise ValueError(f"Unsafe relative path {name!r}")
    return Path(*path.parts)


def within(root, path):
    root = Path(root).resolve()
    target = Path(path)
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Destination escapes setup folder: {target}")
    return target


@contextmanager
def atomic(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        yield tmp
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != 'https':
            raise ValueError("Refusing a download redirect outside HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, digest, target, log=print, size=0):
    """Never unpack or promote a partial download. Preserve partials on transient failures."""
    if not re.fullmatch('[a-fA-F0-9]{64}', digest or '') or urlsplit(url).scheme != 'https':
        raise ValueError(f"Missing pinned HTTPS source for {target.name}")
    digest = digest.lower()
    if target.is_file() and sha256(target) == digest:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    if partial.is_symlink() or (partial.exists() and partial.stat().st_nlink > 1):
        raise ValueError(f"Refusing linked partial download: {partial}")
    client = urllib.request.build_opener(SecureRedirect)
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if size and offset >= size:
            if offset == size and sha256(partial) == digest:
                partial.replace(target)
                return target
            partial.unlink()
            offset = 0
        headers = {'User-Agent': 'Invoke3DStudio-Setup/1', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        log(f"Downloading {target.name} from {urlsplit(url).hostname}" +
            (f" (resuming at {offset // 1048576} MiB)" if offset else ""))
        try:
            with client.open(urllib.request.Request(url, headers=headers), timeout=90) as response:
                if response.status == 206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise ValueError(f"Wrong range for {target.name}")
                elif response.status == 200:
                    offset = 0
                else:
                    raise ValueError(f"HTTP {response.status} for {target.name}")
                total = size or (int(response.headers.get('Content-Length',0)) + offset)
                start = time.monotonic()
                with partial.open('ab' if offset else 'wb') as out:
                    while chunk := response.read(2**20):
                        out.write(chunk)
                        if size and out.tell() > size:
                            raise ValueError(f"Unexpected size for {target.name}")
                        if time.monotonic() - start >= 12:
                            log(f"  {out.tell()//1048576:,} MiB" + (f" / {total//1048576:,} MiB" if total else ""))
                            start = time.monotonic()
            if total and partial.stat().st_size < total:
                raise ConnectionError(f"Interrupted download: {target.name}")
            if sha256(partial) != digest:
                partial.unlink()
                raise ValueError(f"SHA-256 mismatch for {target.name}. File rejected.")
            partial.replace(target)
            return target
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset:
                partial.unlink(missing_ok=True)
            elif exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {exc.code} from {urlsplit(url).hostname} for {target.name}") from None
            if attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"Cannot download {target.name}")


class Context:
    def __init__(self, home, features, log=print):
        self.home = Path(home).resolve()
        self.root = within(self.home, self.home / 'assets')
        self.features = set(features)
        self.log = log

    def fetch(self, url, sha256, name):
        if relative(name).name != name:
            raise ValueError('Expected a download basename')
        return download(url, sha256, within(self.home, self.home / 'downloads' / name), self.log)

    def copy(self, src_file, dst_file):
        dest = within(self.home, dst_file)
        with atomic(dest) as tmp:
            shutil.copyfile(src_file, tmp)
        return dest

    def extract(self, archive_path, destination_dir, prefix='', include=None):
        base = within(self.home, destination_dir)
        prefix = prefix.strip('/') + '/' if prefix else ''
        count = 0
        with zipfile.ZipFile(archive_path) as archive:
            for z in archive.infolist():
                if z.is_dir() or not z.filename.startswith(prefix):
                    continue
                name = z.filename[len(prefix):]
                if include and not include(name):
                    continue
                if stat.S_ISLNK(z.external_attr >> 16):
                    raise ValueError(f"Refusing archive link {name}")
                dest = within(base, base / relative(name))
                if dest.is_file() and dest.stat().st_size == z.file_size:
                    with archive.open(z) as source:
                        if hashlib.file_digest(source, 'sha256').hexdigest() == sha256(dest):
                            count += 1
                            continue
                with archive.open(z) as source, atomic(dest) as tmp, tmp.open('wb') as out:
                    shutil.copyfileobj(source, out, 1024*1024)
                count += 1
        if not count:
            raise ValueError(f"No matching files in {archive_path} under {prefix}")
