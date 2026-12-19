"""Run from the ar directory after bash get.sh, using python build.py."""

import hashlib
import io
import json
import random
import re
import tarfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

sources = {
    "dev": (
        162715645,
        "22271b3500c0e952aedbf0a6d7d3b959a91e1f02612293dce761fe5c87b66117",
        160,
    ),
    "test": (
        243532527,
        "787dc348725c0924ff58c8e379d4ef41a7e488dc2ab2990a0eba4a063856edb1",
        200,
    ),
    "train": (
        1113698891,
        "b19fa9435c0d7587bf0ede7c9da134567b2eb55a06e2e7523547f0a6fcb3eef7",
        1200,
    ),
}
rows = []
other = set()
hashes = set()
for split, (size, sha, n) in sources.items():
    arc = Path(split + ".tar.gz")
    for k in range(240):
        if arc.exists() and arc.stat().st_size == size:
            break
        time.sleep(1)
    with arc.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    meta = {}
    for row in Path(split + ".tsv").read_text().splitlines():
        sid, name, raw, text, _, frames, gender = row.split("\t")
        text = unicodedata.normalize("NFC", text).replace("ـ", "")
        if re.search(r"[\dA-Za-zõچ]", text) or not 32000 <= int(frames) <= 320000:
            continue
        text = " ".join(re.sub("[^ء-غف-يً-ْ ]", " ", text).split())
        if len(text) < 15 or text in other or "قرآن" in text:
            continue
        meta[name] = (sid, text, gender)
    data = []
    Path(split).mkdir(exist_ok=True)
    with tarfile.open(arc, mode="r|gz") as f:
        for m in f:
            name = Path(m.name).name
            if not m.isfile() or name not in meta:
                continue
            sid, text, gender = meta[name]
            b = f.extractfile(m).read()
            x, sr = sf.read(io.BytesIO(b), dtype="float32")
            assert sr == 16000 and x.ndim == 1
            if (
                not np.isfinite(x).all()
                or np.std(x) < 0.0005
                or np.max(np.abs(x)) > 1.01
            ):
                continue
            key = hashlib.sha256(x.tobytes()).hexdigest()
            if key in hashes:
                continue
            hashes.add(key)
            path = Path(split) / name
            sf.write(path, x, 16000, subtype="PCM_16")
            data.append(
                {
                    "audio": str(path),
                    "text": text,
                    "split": split,
                    "speaker": None,
                    "id": "ar_" + path.stem,
                    "sentence_id": sid,
                    "gender": gender,
                    "duration": round(len(x) / sr, 4),
                }
            )
    rng = random.Random(237)
    rng.shuffle(data)
    seen = set()
    first = []
    rest = []
    for d in data:
        (rest if d["text"] in seen else first).append(d)
        seen.add(d["text"])
    other.update(seen)
    data = (first + rest)[:n]
    rng.shuffle(data)
    print(
        split,
        "eligible",
        len(seen) + len(rest),
        "selected",
        len(data),
        "unique prompts",
        len({d["text"] for d in data}),
        sum(d["duration"] for d in data) / 3600,
        "hours",
        flush=True,
    )
    rows.extend(data)
    Path(split + ".jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in data)
    )
out = Path("new.jsonl")
out.write_text(
    "".join(Path(s + ".jsonl").read_text() for s in ("train", "dev", "test"))
)
out.replace("manifest.jsonl")
