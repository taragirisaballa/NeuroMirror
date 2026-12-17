import fnmatch
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DEFAULT_ROOT = Path("data/openneuro")


def list_files(dataset):
    files, token = [], None
    while True:
        query = {"list-type": "2", "prefix": f"{dataset}/"}
        if token:
            query["continuation-token"] = token
        page = urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(query)}", timeout=60).read().decode()
        files += [(key, int(size)) for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page, re.S)]
        match = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        if not match:
            return files
        token = match.group(1)


def download(dataset, patterns=("*",), root=DEFAULT_ROOT, connections=16):
    root = Path(root)
    jobs = []
    for key, size in list_files(dataset):
        relative = key[len(dataset) + 1:]
        target = root / key
        if any(fnmatch.fnmatch(relative, p) for p in patterns) and not (
                target.is_file() and target.stat().st_size == size):
            target.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((key, size, target))
    with ThreadPoolExecutor(connections) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))
    return sum(size for _, size, _ in jobs)


def fetch(key, size, target, attempts=10, timeout=60):
    partial = target.with_name(target.name + ".part")
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(f"{BUCKET}/{urllib.parse.quote(key)}", timeout=timeout) as response, \
                    open(partial, "wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
            if partial.stat().st_size == size:
                partial.rename(target)
                return
        except OSError:
            if attempt == attempts - 1:
                raise
    raise OSError(f"{key}: got {partial.stat().st_size} bytes, expected {size}")
