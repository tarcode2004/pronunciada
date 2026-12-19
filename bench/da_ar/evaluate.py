import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from fit import Adapter, read, ta
from torch.nn.functional import ctc_loss

from pronunciada.text.ipa import token_ids


def substitute(row):
    uid, lp, ids = row
    lut = token_ids()
    swaps = {
        lut[x]: lut[y]
        for pair in ["bp", "td", "kg", "fv", "sz", "mn", "lr", "ʃs", "xħ", "hʔ"]
        for x, y in (pair, pair[::-1])
        if x in lut and y in lut
    }
    choices = [
        i
        for i, x in enumerate(ids)
        if x in swaps
        and (i == 0 or swaps[x] != ids[i - 1])
        and (i + 1 == len(ids) or swaps[x] != ids[i + 1])
    ]
    if not choices:
        return
    index = choices[int(hashlib.sha256(uid.encode()).hexdigest(), 16) % len(choices)]
    z = ids.copy()
    z[index] = swaps[z[index]]
    return uid, lp, z


def loss(data, ada=None):
    out = np.zeros(len(data))
    for idx in ta._batches(data, 16):
        x, tgt, il, tl = ta._collate(data, idx)
        if ada is not None:
            x = torch.from_numpy(np.stack([ada(a) for a in x.numpy()]))
        else:
            x = x.log_softmax(-1)
        blank = torch.logaddexp(x[..., 0], x[..., 3]).unsqueeze(-1)
        x = torch.cat([blank, x[..., 1:3], x[..., 4:]], dim=-1)
        out[idx] = ctc_loss(x.transpose(0, 1), tgt, il, tl, reduction="none")
    assert np.isfinite(out).all()
    return out


def evaluate(lang):
    a = Adapter.from_file(lang + "/candidate.npz")
    dev, _ = read(lang, "dev")
    lens = np.array([len(r[2]) for r in dev])
    devloss = [loss(dev, ad) / lens for ad in (None, a)]
    stats = {}
    for label, y in zip(["base", "candidate"], devloss):
        stats[label] = {
            "median": float(np.median(y)),
            "p95": float(np.quantile(y, 0.95)),
        }
    rows, texts = read(lang, "test")
    bad = [substitute(row) for row in rows]
    valid = [i for i, b in enumerate(bad) if b is not None]
    values = []
    for ad in (None, a):
        good = loss(rows, ad)
        errs = loss([bad[i] for i in valid], ad)
        wins = np.zeros(len(rows))
        wins[valid] = (errs > good[valid]).astype(float) + 0.5 * (errs == good[valid])
        values.extend([good, wins])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[texts[r[0]]].append(i)
    vec = np.column_stack(
        [*values, [len(r[2]) for r in rows], [int(b is not None) for b in bad]]
    )
    m = np.stack([vec[ids].sum(0) for ids in groups.values()])

    def metrics(a):
        g, b, h, d, l, n = a.T
        return np.array([g / l, h / l, 1 - h / g, b / n, d / n, (d - b) / n]).T

    names = [
        "raw_ctc",
        "candidate_ctc",
        "relative_drop",
        "raw_preference",
        "candidate_preference",
        "preference_change",
    ]
    z = metrics(m.sum(0))
    boot = metrics(
        m[np.random.default_rng(173).integers(len(m), size=(3000, len(m)))].sum(1)
    )
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    ok = bool(z[2] >= 0.03 and z[5] >= -0.02)
    res = {
        "test": len(rows),
        "prompts": len(groups),
        "pairs": len(valid),
        "metrics": dict(zip(names, z)),
        "intervals": dict(zip(names, ci.T.tolist())),
        "dev": stats,
        "eligible": ok,
    }
    Path(lang, "results.json").write_text(json.dumps(res, indent=2))
    print(lang, res)


if __name__ == "__main__":
    evaluate(sys.argv[1])
