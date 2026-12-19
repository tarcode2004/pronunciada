import ctypes as C

e = C.CDLL("libespeak-ng.so.1")
e.espeak_Initialize(2, 0, None, 0)
e.espeak_TextToPhonemes.restype = C.c_char_p


def ipa(s, lang="da"):
    if e.espeak_SetVoiceByName(lang.encode()) != 0:
        raise ValueError(f"Missing eSpeak voice {lang}")
    p = C.c_char_p(s.encode())
    out = []
    while p.value:
        out.append(e.espeak_TextToPhonemes(C.byref(p), 1, 2).decode())
    return " ".join(out).strip()
