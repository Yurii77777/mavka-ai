"""Bring the store of knowledge from Hugging Face, once. Needs CPython 3.14+ (zstd is in its library).

An archive is downloaded (a broken download goes on from its place), checked, unpacked and removed before the
next one. The dates of the files are kept: the store compares them. A finished store is not touched again.

usage: HF_TOKEN=... python3 -I serve/store.py FOLDER       makes FOLDER/kb and FOLDER/tok.json
"""
from pathlib import Path
import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "Yurets777/mavka-kb"
REVISION = "8bfc2be25a56b38af9c8e487fab2f2b9107216e5"
ROOM = 45 << 30         # bytes: the unpacked store and the archive that is being unpacked
BLOCK = 1 << 20


class Redirect(urllib.request.HTTPRedirectHandler):
    """The token is for Hugging Face alone, not for the storage it sends us to."""
    def redirect_request(self, request, *args):
        new = super().redirect_request(request, *args)
        if new and urllib.parse.urlsplit(new.full_url).netloc != urllib.parse.urlsplit(request.full_url).netloc:
            new.remove_header("Authorization")
        return new


def opened(name, start=0):
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    request = urllib.request.Request(f"{host}/datasets/{REPO}/resolve/{REVISION}/{name}")
    if os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    if start:
        request.add_header("Range", f"bytes={start}-")
    return urllib.request.build_opener(Redirect).open(request, timeout=60)


def download(name, path, tries=20):
    for n in range(tries):
        start = path.stat().st_size if path.exists() else 0
        try:
            with opened(name, start) as r:
                if start and r.status != 206:
                    start = 0
                size = start + int(r.headers["Content-Length"])
                done, shown = start, time.monotonic()
                with path.open("ab" if start else "wb") as f:
                    while block := r.read(BLOCK):
                        f.write(block)
                        done += len(block)
                        if time.monotonic() - shown > 15:
                            shown = time.monotonic()
                            print(f"{name}: {done * 100 // size}%", flush=True)
            if done == size:
                return
            why = "the connection ended early"
        except urllib.error.HTTPError as e:
            if e.code == 416:                       # everything is here already
                return
            if e.code in (401, 403, 404):
                sys.exit(f"Hugging Face refused ({e.code}): the dataset {REPO} is private, HF_TOKEN must be able to read it")
            why = e.code
        except OSError as e:
            why = type(e).__name__
        print(f"{name}: {why}, again", flush=True)
        time.sleep(min(2 ** n, 60))
    sys.exit(f"{name}: no luck after {tries} tries. Run it again, it goes on from its place")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(path, folder):
    from compression import zstd
    with zstd.open(path) as plain, tarfile.open(fileobj=plain, mode="r|") as tar:
        tar.extractall(folder, filter="data")


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    mark, parts = folder / "store.revision", folder / "download"
    if mark.exists() and mark.read_text().strip() == REVISION:
        print("the store is in its place")
        return
    if (folder / "kb").exists() and not parts.exists():
        sys.exit(f"{folder}/kb is there, but not from this revision. Move it away first: nothing is overwritten")
    parts.mkdir(exist_ok=True)
    with opened("SHA256SUMS") as r:
        sums = [line.split() for line in r.read().decode().splitlines() if line.strip()]
    for total, name in sorted(sums, key=lambda s: "world" not in s[1]):        # the largest first, while there is room
        name = name.lstrip("*")
        done, path = parts / (name + ".done"), parts / name
        if done.exists():
            continue
        if not path.exists() and len(list(parts.iterdir())) == 0 and shutil.disk_usage(folder).free < ROOM:
            sys.exit(f"not enough room in {folder}: {ROOM >> 30} GB are needed")
        download(name, path)
        print(f"{name}: checking", flush=True)
        if digest(path) != total:
            path.unlink()
            sys.exit(f"{name}: the checksum differs, the file is removed. Run it again")
        print(f"{name}: unpacking", flush=True)
        unpack(path, folder)
        done.touch()
        path.unlink()
    mark.write_text(REVISION + "\n")
    shutil.rmtree(parts)
    print("the store is ready")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
