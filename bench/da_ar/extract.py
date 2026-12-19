import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pronunciada.acoustic import AcousticModel


def init():
    global model
    model = AcousticModel(threads=1)


def job(row):
    x, s = sf.read(row["audio"], dtype="float32")
    assert s == 16000 and x.ndim == 1
    f = Path("lp", Path(row["audio"]).stem + ".npy")
    if not f.exists():
        z = model.posteriors(x)
        assert z.shape[1] == 127 and np.isfinite(z).all()
        with f.with_suffix(".tmp").open("wb") as o:
            np.save(o, z.astype("float16"))
        f.with_suffix(".tmp").replace(f)
    return len(x)


if __name__ == "__main__":
    import os

    os.chdir(sys.argv[1])
    Path("lp").mkdir(exist_ok=True)
    start = time.time()
    with mp.Pool(7, init) as pool:
        rows = list(map(json.loads, Path("manifest.jsonl").read_text().splitlines()))
        for i, n in enumerate(pool.imap_unordered(job, rows, chunksize=3)):
            if i % 100 == 0:
                print(i, round(time.time() - start, 2), flush=True)
    print(len(rows), "done")
