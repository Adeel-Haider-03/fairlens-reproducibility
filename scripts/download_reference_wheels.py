"""Download only exact-version compatible PyPI wheels and verify published SHA256.

Uses concurrent independent package downloads; installs nothing. No credentials
or mirror substitutions. The retained index record includes exact upstream URLs.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlparse

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".reference-cache/wheels"


def ranged_download(url, target, size):
    """Bounded parallel byte ranges for the few stalled CDN objects."""
    folder = Path(tempfile.mkdtemp(prefix="ranges-", dir=DEST.parent))
    chunk_size = 512*1024
    spans = [(i, min(i+chunk_size, size)-1) for i in range(0,size,chunk_size)]
    def chunk(span):
        start,end = span
        path = folder / str(start)
        header = folder / f"{start}.headers"
        subprocess.run(["curl.exe","--fail","--silent","--show-error","--location","--retry","2",
                        "--connect-timeout","20","--max-time","180","--range",f"{start}-{end}",
                        "--dump-header",str(header),"--output",str(path),url],check=True)
        if path.stat().st_size != end-start+1 or f"content-range: bytes {start}-{end}/{size}" not in header.read_text().lower():
            raise RuntimeError("CDN returned an unexpected byte range")
        return path
    with ThreadPoolExecutor(max_workers=8) as pool:
        pieces = list(pool.map(chunk,spans))
    with target.open("xb") as stream:
        for path in pieces:
            stream.write(path.read_bytes())


def download(item):
    name, version = item
    response = subprocess.run(["curl.exe", "--fail", "--silent", "--show-error", "--location",
                               "--retry", "2", "--max-time", "90",
                               f"https://pypi.org/pypi/{name}/{version}/json"],
                              capture_output=True, check=True)
    metadata = json.loads(response.stdout)
    priorities = {tag: rank for rank, tag in enumerate(sys_tags())}
    candidates = []
    for release in metadata["urls"]:
        if release["packagetype"] != "bdist_wheel" or release["yanked"]:
            continue
        _, _, _, tags = parse_wheel_filename(release["filename"])
        common = tags & priorities.keys()
        if common:
            candidates.append((min(priorities[tag] for tag in common), release))
    if not candidates:
        raise RuntimeError(f"No compatible non-yanked wheel for {name}=={version}")
    release = min(candidates, key=lambda item: item[0])[1]
    path = DEST / release["filename"]
    expected = release["digests"]["sha256"]
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Existing wheel differs: {path}")
    else:
        if urlparse(release["url"]).scheme != "https" or urlparse(release["url"]).netloc != "files.pythonhosted.org":
            raise RuntimeError("Wheel URL is outside the official PyPI file host")
        partial = path.with_suffix(".range-partial")
        if partial.exists():
            raise RuntimeError(f"Interrupted download preserved; choose a new temporary path: {partial}")
        ranged_download(release["url"],partial,release["size"])
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Downloaded wheel checksum mismatch: {path}")
        partial.rename(path)
    return name, {"version": version, "filename": path.name, "sha256": expected, "url": release["url"]}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    packages = dict(line.split("==") for line in (ROOT / "research/environments/windows-cp311-candidate.txt").read_text().splitlines())
    result = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, item) for item in packages.items()]
        for future in as_completed(futures):
            name, record = future.result()
            result[name] = record
            print(f"Verified {len(result)}/{len(packages)}: {name}", flush=True)
    path = ROOT / "research/environments/windows-cp311.pypi.json"
    if not path.exists():
        path.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
