import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

rows = [json.loads(x) for x in Path("manifest.jsonl").read_text().splitlines()]
assert len({x["id"] for x in rows}) == len(rows)
seen = set()
words = set()
for name in ["train", "dev", "test"]:
    subset = [x for x in rows if x["split"] == name]
    sentences = {x["text"] for x in subset}
    assert not sentences.intersection(words)
    words.update(sentences)
    seconds = 0
    for r in subset:
        path = Path(r["audio"])
        with wave.open(str(path)) as f:
            assert (
                f.getframerate() == 16000
                and f.getsampwidth() == 2
                and f.getnchannels() == 1
            )
            assert f.getnframes() == r["samples"]
            samples = f.readframes(f.getnframes())
            digest = hashlib.sha256(samples).digest()
            assert digest not in seen
            seen.add(digest)
            seconds += r["samples"] / 16000
    print(
        name,
        len(subset),
        "rows,",
        len(sentences),
        "prompts,",
        round(seconds / 3600, 4),
        "hours",
        Counter(x["gender"] for x in subset),
    )
