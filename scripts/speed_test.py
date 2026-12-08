"""Measure single vs parallel range-download throughput from HF CDN."""
import threading
import time
import urllib.request

URL = ("https://huggingface.co/datasets/iamshnoo/alpaca-cleaned-persian/resolve/main/"
       "data/train-00000-of-00001-7ba04e15463e1945.parquet")
SIZE = 25446305
DURATION = 15


def worker(idx, nthreads, counter):
    start = idx * (SIZE // nthreads)
    end = SIZE - 1 if idx == nthreads - 1 else (idx + 1) * (SIZE // nthreads) - 1
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            while time.time() - t0 < DURATION:
                chunk = r.read(65536)
                if not chunk:
                    break
                counter[idx] += len(chunk)
    except Exception as e:
        print("worker error:", e)


def run(nthreads):
    counter = [0] * nthreads
    threads = [threading.Thread(target=worker, args=(i, nthreads, counter)) for i in range(nthreads)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    dt = time.time() - t0
    total = sum(counter)
    print(f"threads={nthreads}: {total/dt/1024:.1f} KB/s aggregate over {dt:.1f}s")


if __name__ == "__main__":
    run(1)
    run(4)
    run(8)
    run(16)
