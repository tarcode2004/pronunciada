"""Create Danish FLEURS subsets. Run here using python prepare.py"""

import hashlib
import io
import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

SRC = Path("raw/data/da_dk")
sizes = {"train": 1200, "dev": 160, "test": 200}


def rank(v):
    return hashlib.sha256(("da20261219" + v).encode()).hexdigest()


def output(path, rows):
    temp = Path(path + ".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    temp.replace(path)


chosen = []
seen = set()
for split, n in sizes.items():
    rows = [x.split("\t") for x in (SRC / (split + ".tsv")).read_text().splitlines()]
    rows.sort(key=lambda r: rank(r[1]))
    keys = Counter()

    def order(r, keys=keys):
        k = r[3]
        keys[k] += 1
        return (keys[k], rank(r[1]))

    rows.sort(key=order)
    subset = []
    for key, wav, raw, normalized, phones, count, gender in rows:
        if normalized in seen or not normalized or int(count) < 16000:
            continue
        subset.append(
            {
                "audio": f"wav/{split}/{wav}",
                "id": "da_" + wav[:-4],
                "split": split,
                "speaker": None,
                "text": normalized,
                "raw_text": raw,
                "prompt_id": key,
                "gender": gender,
                "samples": int(count),
            }
        )
        if len(subset) == n:
            break
    assert len(subset) == n
    seen.update(r["text"] for r in subset)
    chosen.extend(subset)
    print(
        split,
        len(subset),
        len({r["text"] for r in subset}),
        Counter(r["gender"] for r in subset),
        sum(r["samples"] for r in subset) / 16000 / 3600,
        flush=True,
    )
assert len({r["id"] for r in chosen}) == len(chosen)
output("planned.jsonl", chosen)
if "--plan" in sys.argv:
    sys.exit()


def extract(split):
    src = SRC / "audio" / (split + ".tar.gz")
    while not src.exists():
        time.sleep(1)
    meta = next(
        x
        for x in json.loads(Path("archives.json").read_text())
        if x["path"] == str(src.relative_to("raw"))
    )
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["lfs"]["oid"]
    group = [r for r in chosen if r["split"] == split]
    tab = {Path(r["audio"]).name: r for r in group}
    Path("wav", split).mkdir(exist_ok=True, parents=True)
    with tarfile.open(src, "r|gz") as tar:
        for item in tar:
            name = Path(item.name).name
            if name not in tab:
                continue
            r = tab.pop(name)
            x, sr = sf.read(io.BytesIO(tar.extractfile(item).read()), dtype="float32")
            assert (
                x.ndim == 1 and sr == 16000 and np.isfinite(x).all() and x.std() > 1e-5
            ), (r, len(x), sr)
            r["samples"] = len(x)
            if np.max(np.abs(x)) > 1:
                x = x / np.max(np.abs(x))
            sf.write(r["audio"], x, sr, subtype="PCM_16")
            info = sf.info(r["audio"])
            assert (
                info.frames == len(x)
                and info.samplerate == 16000
                and info.channels == 1
            )
    assert not tab, list(tab)[:5]
    output(split + ".jsonl", group)
    print(split, "DONE", flush=True)


from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(3) as pool:
    list(pool.map(extract, sizes))
output("manifest.jsonl", chosen)
