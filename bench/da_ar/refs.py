import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

from pronunciada.text.generic import reference_from_ipa
from pronunciada.text.ipa import to_ids

from speak import ipa

m = None


def transcribe(text, lang):
    global m
    if lang == "ar":
        if (
            not re.search("[\u064b-\u0652]", text)
            or len(re.findall("[\u064b-\u0652]", text)) < len(text) / 6
        ):
            if m is None:
                from mishkal.tashkeel import TashkeelClass

                m = TashkeelClass()
            text = m.tashkeel(text).strip()
        text = re.sub("[\u064b-\u0650]$", "", text)
    return (
        " al.laːh ".join(
            ipa(x, lang) if x.strip() else ""
            for x in re.split(r"\bAll[aā]h\b", text, flags=re.IGNORECASE)
        )
        .replace("ε", "ɛ")
        .replace("?", "")
        .strip()
    )


def tokens(s):
    ref = reference_from_ipa(s)
    return [n for p in ref.phones for n in to_ids(p.ipa)], ref.warnings


def job(arg):
    lang, row = arg
    try:
        s = transcribe(row["text"], lang)
        ids, warn = tokens(s)
        return dict(row, ipa=s, ids=ids, warnings=warn)
    except (ValueError, KeyError) as e:
        return dict(row, error=str(e))


if __name__ == "__main__":
    lang = sys.argv[1]
    rows = list(map(json.loads, Path(lang, "manifest.jsonl").read_text().splitlines()))
    with (
        mp.Pool(5 if lang == "ar" else 2) as pool,
        open(lang + "/targets.jsonl", "w") as f,
    ):
        for i, row in enumerate(pool.imap(job, [(lang, r) for r in rows], chunksize=5)):
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            if i % 100 == 0:
                print(i, flush=True)
