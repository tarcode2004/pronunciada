"""Small checks on synthetic posteriors. Run directly after installing the benchmark dependencies."""

import numpy as np
from pronunciada.text.ipa import token_ids

from evaluate import loss, substitute
from fit import Adapter, ta
from refs import tokens, transcribe


def main():
    for lang, txt in [("da", "En stille dag"), ("ar", "في يوم جميل")]:
        target = transcribe(txt, lang)
        ids, warnings = tokens(target)
        assert len(ids) > 4 and all(i > 3 for i in ids), (target, warnings)
    ids = token_ids()
    logits = np.full((12, 127), -17.0, dtype=np.float32)
    y = np.array([ids["b"], ids["a"]])
    logits[:, 0] = 0
    for i, letter in [(2, "b"), (7, "a")]:
        logits[i, 0] = -16
        logits[i, ids[letter]] = 0
    ref = ("check", logits, y)
    alt = substitute(ref)
    assert np.array_equal(alt[2], [ids["p"], ids["a"]])
    trials = [ref, alt]
    raw = loss(trials)
    assert raw[0] < raw[1]
    identity = Adapter(ta.export(ta.make_net("linear")))
    np.testing.assert_allclose(raw, loss(trials, identity), atol=1e-5)
    print("Front ends, edit generation and identity equivalence passed.")


if __name__ == "__main__":
    main()
