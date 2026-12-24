"""Download only the parquet columns and paper text needed for training."""
import argparse
import gzip
import io
import json
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
import requests

from model.paths import DATA

QASPER = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
REVISIONS = {
    "web": ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc"),
    "wiki": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
    "papers": ("common-pile/arxiv_papers_filtered", "033cf7f53f9b348deec868c1a5a48484f3ee9e52"),
}
MIX = {"web": 60, "wiki": 20, "papers": 20}


# Load the papers and annotated questions for one split
def qasper(split):
    path = DATA / "qasper.tgz"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        response = requests.get(QASPER, timeout=120)
        response.raise_for_status()
        path.with_suffix(".tmp").write_bytes(response.content)
        path.with_suffix(".tmp").replace(path)
    with tarfile.open(path) as archive:
        return json.load(archive.extractfile(f"qasper-{split}-v0.3.json"))


# Source file locations for the pinned dataset versions
def urls(source):
    repo, rev = REVISIONS[source]
    files = {
        "web": ("sample/10BT/{:03d}_00000.parquet", 14),
        "wiki": ("20231101.en/train-{:05d}-of-00041.parquet", 41),
        "papers": ("arxiv-papers-{:04d}.json.gz", 8),
    }
    pattern, total = files[source]
    for index in range(total):
        yield f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{pattern.format(index)}"


class RemoteFile(io.RawIOBase):
    """A seekable HTTP file. Check every range to avoid training on a truncated response."""

    # Keep track of the file size, current position and read buffer
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.pos = 0
        self.size = None
        self.cache_start = 0
        self.cache = b""
        self.fetch(0, 1)

    # Request only the range of bytes needed by the parquet reader
    def fetch(self, start, end):
        for attempt in range(5):
            try:
                header = {"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"}
                with self.session.get(self.url, headers=header, stream=True, timeout=90) as r:
                    r.raise_for_status()
                    content_range = r.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start}-{end-1}/"):
                        raise IOError(f"Unexpected HTTP range {content_range!r}")
                    self.size = int(content_range.split("/")[-1])
                    buf = r.content
                    if len(buf) != end-start:
                        raise IOError("Truncated download")
                    return buf
            except (requests.RequestException, IOError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    # Allow PyArrow to open this like a file for reading
    def readable(self):
        return True

    # Parquet needs to jump between the footer and the data
    def seekable(self):
        return True

    # Current byte offset in the remote file
    def tell(self):
        return self.pos

    # Move the offset relative to the start, current position or end
    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    # Reuse bytes already downloaded before making another request
    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        # Parquet requests a new column range for each group. Read ahead to
        # avoid a separate round trip for every 1-2 MB of training text.
        if not (self.cache_start <= self.pos and end <= self.cache_start+len(self.cache)):
            self.cache_start = self.pos
            self.cache = self.fetch(self.pos, min(self.size, max(end, self.pos+(16 << 20))))
        offset = self.pos-self.cache_start
        data = self.cache[offset:offset+end-self.pos]
        self.pos = end
        return data

    # Copy the requested bytes into the buffer provided by the reader
    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    # Release the connection when done with this file
    def close(self):
        self.session.close()
        super().close()


# Reading the text from one corpus at a time
def documents(source):
    import pyarrow.parquet as pq
    for url in urls(source):
        with RemoteFile(url) as f:
            if source == "papers":
                with gzip.GzipFile(fileobj=io.BufferedReader(f, 4 << 20)) as stream:
                    for line in stream:
                        row = json.loads(line)
                        yield row["id"], row["text"]
            else:
                parquet = pq.ParquetFile(f)
                print(source, "row groups", parquet.num_row_groups, flush=True)
                for batch in parquet.iter_batches(batch_size=512, columns=["text"], use_threads=False):
                    for text in batch.column(0).to_pylist():
                        yield "", text


# Filtering and cleaning the raw document text
def clean(text):
    return re.sub(r"[ \t]+", " ", text.replace("\x00", "")).strip()


# Collect a smaller local sample and skip the excluded paper ids
def sample(source, target, excluded):
    output = DATA / f"{source}.jsonl"
    if output.exists() and output.stat().st_size >= target:
        return
    n = 0
    tmp = output.with_suffix(".part")
    with tmp.open("w", encoding="utf8") as out:
        for key, text in documents(source):
            if key in excluded or not text:
                continue
            text = clean(text)
            if len(text) < 200:
                continue
            out.write(json.dumps([key, text], ensure_ascii=False) + "\n")
            n += len(text)
            if n >= target:
                break
        else:
            raise RuntimeError(f"{source} ran out at {n} characters")
    tmp.replace(output)
    print(source, n, "characters ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--characters", type=int, default=20_000_000)
    args = parser.parse_args()
    excluded = set(qasper("train")) | set(qasper("dev"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(sample, src, args.characters * pct // 100, excluded)
                for src, pct in MIX.items()]
        for job in jobs:
            job.result()
