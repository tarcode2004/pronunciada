import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.pipeline import train_adapter as ta
from pronunciada.adapter import Adapter

torch.set_num_threads(4)


def read(lang, split):
    rows = []
    texts = {}
    for r in map(json.loads, Path(lang, "targets.jsonl").read_text().splitlines()):
        if r["split"] != split:
            continue
        if "error" in r:
            continue
        lp = np.load(Path(lang, "lp", Path(r["audio"]).stem + ".npy"))
        ids = np.array(r["ids"], np.int64)
        if len(ids) < 1 or len(ids) + int(np.sum(ids[1:] == ids[:-1])) > len(lp):
            continue
        rows.append((r["id"], lp, ids))
        texts[r["id"]] = r["text"]
    return rows, texts


def run(lang):
    train, _ = read(lang, "train")
    val, _ = read(lang, "dev")
    assert len(train) > 1100 and len(val) > 140
    ta.HP.update(max_epochs=10, patience=3, batch=16)
    print(lang, len(train), len(val), ta.HP, flush=True)
    net, hist, v = ta.train_one(
        "linear", train, val, log_fn=lambda s: print(s, flush=True)
    )
    path = Path(lang, "candidate.npz")
    np.savez(path, **ta.export(net))
    ada = Adapter.from_file(path)
    x = val[0][1].astype("f")
    np.testing.assert_allclose(
        ada(x), net(torch.from_numpy(x)[None]).detach().numpy()[0], atol=3e-5
    )
    Path(lang, "training.json").write_text(
        json.dumps(
            {
                "train": len(train),
                "dev": len(val),
                "params": ta.HP,
                "history": hist,
                "best": v,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
