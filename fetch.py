"""Fetch small, pinned byte ranges of native Breakthrough Listen SIGPROC scans."""

import hashlib
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import numpy as np

ROOT = Path(__file__).resolve().parent
SCANS = ROOT / "data/scans.json"
CACHE = ROOT / "cache"
WIDTH = 128
STEPS = 16
BLOCK_WIDTH = 32768
COARSE_CHANNELS = (16, 41)
OFFSETS = {"train": 180224, "cal": 425984, "test": 688128}


def get_range(url, start, size):
    req = Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=45) as response:
                bounds, total = response.headers["Content-Range"].split("/")
                if (
                    response.status != 206
                    or bounds != f"bytes {start}-{start + size - 1}"
                ):
                    raise ValueError(f"Wrong range for {url}: {bounds}")
                data = response.read(size + 1)
                if len(data) != size:
                    raise IOError(f"Incomplete byte range from {url}")
                return data, int(total)
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def read_scan(scan):
    archive = scan["url"]
    header, total = get_range(archive, 0, 1024)
    start = header.index(b"HEADER_END") + len("HEADER_END")

    def offset(key):
        tag = struct.pack("<i", len(key)) + key.encode()
        return header.index(tag) + len(tag)

    def field(key, fmt):
        return struct.unpack_from(fmt, header, offset(key))[0]

    n = field("nchans", "<i")
    p = offset("source_name")
    source = header[p + 4 : p + 4 + field("source_name", "<i")].decode()
    assert source.upper() == scan["target"] and field("telescope_id", "<i") == 6
    assert field("nbits", "<i") == 32 and field("nifs", "<i") == 1
    assert (
        n == 2**26
        and (total - start) % (4 * n) == 0
        and (total - start) // (4 * n) >= STEPS
    )
    df = field("foff", "<d")
    f0 = field("fch1", "<d")
    dt = field("tsamp", "<d")
    assert 2.7 < abs(df) * 1e6 < 3.0 and 17 < dt < 19
    starts = [c * 2**20 + OFFSETS[scan["split"]] for c in COARSE_CHANNELS]
    jobs = [start + 4 * (i * n + b) for b in starts for i in range(STEPS)]

    def read_row(pos):
        raw, _ = get_range(archive, pos, BLOCK_WIDTH * 4)
        return np.frombuffer(raw, dtype="<f4")

    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(read_row, jobs))
    blocks = np.stack(rows).reshape(len(starts), STEPS, BLOCK_WIDTH)
    if not np.isfinite(blocks).all():
        raise ValueError(f"Nonfinite data in {source}")
    digest = hashlib.sha256(blocks.astype("<f4").tobytes()).hexdigest()
    info = dict(
        sha256=digest,
        first_channels=starts,
        first_mhz=[f0 + b * df for b in starts],
        df_mhz=df,
        dt_s=dt,
        mjd=field("tstart", "<d"),
        total_file_bytes=total,
    )
    return blocks, info


def fetch():
    CACHE.mkdir(exist_ok=True)
    scans = json.loads(SCANS.read_text())
    hashes = ROOT / "data/receipts.json"
    expected = json.loads(hashes.read_text()) if hashes.exists() else {}

    def one(scan):
        target = scan["target"]
        path = CACHE / (target + ".npy")
        if path.exists() and target in expected:
            data = np.load(path)
            info = expected[target]
            assert (
                hashlib.sha256(data.astype("<f4").tobytes()).hexdigest()
                == info["sha256"]
            )
        else:
            data, info = read_scan(scan)
            if target in expected and info != expected[target]:
                raise ValueError(f"Input changed: {target}")
            np.save(path, data)
        return target, info

    with ThreadPoolExecutor(4) as ex:
        receipts = dict(ex.map(one, scans))
    if not expected:
        hashes.write_text(json.dumps(receipts, sort_keys=True, indent=2) + "\n")
    print(f"{len(receipts)} verified telescope scans")


if __name__ == "__main__":
    fetch()
