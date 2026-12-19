import hashlib
import json
from collections import Counter
from pathlib import Path

import soundfile as sf

rows = [json.loads(r) for r in Path("manifest.jsonl").read_text().splitlines()]
assert len({r["id"] for r in rows}) == len(rows)
assert len({Path(r["audio"]).stem for r in rows}) == len(rows)
previous = set()
hashes = set()
for split, count in zip(["train", "dev", "test"], [1200, 160, 200]):
    a = [r for r in rows if r["split"] == split]
    assert len(a) == count
    texts = {r["text"] for r in a}
    assert not previous & texts
    previous |= texts
    for r in a:
        f = Path(r["audio"])
        i = sf.info(f)
        assert i.channels == 1 and i.samplerate == 16000 and i.subtype == "PCM_16"
        assert abs(i.duration - r["duration"]) < 0.001
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert digest not in hashes
        hashes.add(digest)
    print(
        split,
        count,
        "utterances",
        len(texts),
        "unique texts",
        round(sum(x["duration"] for x in a) / 3600, 4),
        "hours",
        Counter(x["gender"] for x in a),
    )
print(len(hashes), "unique PCM files.")
