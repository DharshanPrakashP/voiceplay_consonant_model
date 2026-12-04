"""Local verification script for TalkSplash ConsonantDetector (Indian-English + synthetic)."""

import base64
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from inference import ConsonantDetector


def main() -> None:
    detector = ConsonantDetector()
    rng = np.random.default_rng(7)
    sr = 16000
    n = 3200  # 200 ms
    t = np.arange(n, dtype=np.float32) / sr

    # 1. Silence / fan hum
    hum = (0.01 * np.sin(2 * np.pi * 60 * t) + rng.normal(0, 0.002, n)).astype(np.float32)
    r_hum = detector.predict(base64.b64encode(hum.tobytes()).decode("utf-8"), threshold=0.5, session_id="t1")
    print("Fan hum:", r_hum)
    assert not r_hum["is_consonant"], "Fan hum should not trigger consonant"

    # 2. Hand clap / desk tap impulse
    clap = np.zeros(n, dtype=np.float32)
    clap[1000:1240] = rng.normal(0, 1, 240).astype(np.float32) * np.exp(-np.linspace(0, 7.0, 240, dtype=np.float32)) * 0.6
    r_clap = detector.predict(base64.b64encode(clap.tobytes()).decode("utf-8"), threshold=0.5, session_id="t1")
    print("Hand clap:", r_clap)
    assert not r_clap["is_consonant"], "Hand clap should not trigger consonant"

    # 3. Cough / throat-clear burst
    white = rng.normal(0, 1, n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    cough = np.fft.irfft(spec * (1.0 / (1.0 + (freqs / 450.0) ** 1.2) + 0.35), n=n).astype(np.float32)
    cough = (cough * np.exp(-np.linspace(0, 2.5, n, dtype=np.float32)) * 0.4 / (np.std(cough) + 1e-6)).astype(np.float32)
    r_cough = detector.predict(base64.b64encode(cough.tobytes()).decode("utf-8"), threshold=0.5, session_id="t1")
    print("Cough:", r_cough)
    assert not r_cough["is_consonant"], "Cough should not trigger consonant"

    # 4. Pure synthetic vowel
    vowel = (0.15 * np.sin(2 * np.pi * 160 * t) + 0.06 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
    r_vowel = detector.predict(base64.b64encode(vowel.tobytes()).decode("utf-8"), threshold=0.5, session_id="t1")
    print("Synthetic vowel:", r_vowel)
    assert not r_vowel["is_consonant"], "Pure vowel should not trigger consonant"

    # 3. Real Indian-English (en-IN) consonant letters & sounds if cached
    cache_dir = os.path.join(os.path.dirname(__file__), "data", "en_in_cache")
    for fname, expected in [
        ("letters_b.npy", True),
        ("letters_k.npy", True),
        ("letters_s.npy", True),
        ("letters_t.npy", True),
        ("syllables_ja.npy", True),
        ("syllables_ta.npy", True),
        ("syllables_ka.npy", True),
        ("syllables_pa.npy", True),
        ("sustained_sss.npy", True),
        ("vowels_ae.npy", False),
        ("vowels_ah.npy", False),
        ("vowels_eh.npy", False),
        ("vowels_eee.npy", False),
        ("vowels_ooo.npy", False),
    ]:
        fpath = os.path.join(cache_dir, fname)
        if os.path.exists(fpath):
            full = np.load(fpath).astype(np.float32)
            if fname.startswith("vowels_") and full.size >= 4800:
                pcm = full[1200:6000] if full.size >= 6000 else full[1200:]
            elif fname in {"letters_s.npy", "sustained_sss.npy"} and full.size >= 4800:
                pcm = full[-4800:]
            else:
                pcm = full[:4800] if full.size >= 4800 else full
            res = detector.predict(base64.b64encode(pcm.tobytes()).decode("utf-8"), threshold=0.5, session_id="en_in")
            print(f"{fname}:", res)
            assert res["is_consonant"] == expected, f"Expected {expected} for {fname}, got {res}"

    print("All local Indian-English consonant model checks passed!")


if __name__ == "__main__":
    main()
