#!/usr/bin/env python3
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

def download(url: str, dst: str, workers: int = 8):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        size = int(r.headers["Content-Length"])
    print(f"Downloading {os.path.basename(dst)} ({size/1024/1024:.1f} MiB) with {workers} threads...", flush=True)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.truncate(size)
    chunk = (size + workers - 1) // workers
    t0 = time.monotonic()

    def fetch(idx: int):
        start = idx * chunk
        end = min(size - 1, (idx + 1) * chunk - 1)
        if start > end:
            return
        for attempt in range(4):
            try:
                rq = urllib.request.Request(final_url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(rq, timeout=30) as resp:
                    pos = start
                    with open(tmp, "r+b") as fh:
                        while True:
                            buf = resp.read(262144)
                            if not buf:
                                break
                            fh.seek(pos)
                            fh.write(buf)
                            pos += len(buf)
                return
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(1)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch, range(workers)))
    os.replace(tmp, dst)
    dt = time.monotonic() - t0
    print(f"Done {os.path.basename(dst)} in {dt:.1f}s ({size/1024/1024/dt:.2f} MiB/s)", flush=True)

if __name__ == "__main__":
    download(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
