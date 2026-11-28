"""Live mic test: speak, see Sarvam's transcript, latency and how OUR rules parse it.
Run from proj:  python tools/live_stt.py   [pa-IN|hi-IN|en-IN]   [codemix|transcribe|translit]
Enter = start recording, Enter again = stop and send. Type q + Enter to quit. Spends credits."""
import sys, threading
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assistive.sarvam_stt import SarvamSTT

lang = sys.argv[1] if len(sys.argv) > 1 else "pa-IN"
mode = sys.argv[2] if len(sys.argv) > 2 else "codemix"
stt = SarvamSTT(language=lang, mode=mode)
print("Sarvam:", stt.describe())
if not stt.available:
    sys.exit("Sarvam is not available (check SARVAM_API_KEY and 'pip install sarvamai').")

try:
    from assistive.commands import CommandRouter
    router = CommandRouter()
except Exception as e:                                   # noqa: BLE001
    router = None
    print("router not loaded:", e)

while True:
    if input("\nEnter = record (q = quit): ").strip().lower() == "q":
        break
    chunks = []
    stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                            callback=lambda d, f, t, s: chunks.append(d.copy()))
    stream.start()
    input("Recording... speak, then press Enter to stop")
    stream.stop(); stream.close()
    if not chunks:
        print("no audio captured"); continue
    pcm = np.concatenate(chunks).tobytes()
    print(f"{len(pcm) / 32000:.1f} s of audio -> Sarvam ({lang}, {mode})...")
    r = stt.transcribe_pcm(pcm)
    if not r["ok"]:
        print("FAILED:", r["error"]); continue
    print(f"transcript: {r['text']}   [{stt.last_latency_ms} ms]")
    if router and r["text"]:
        p = router.parse(r["text"])
        print(f"our rules : intent={p.intent}  destination={getattr(p, 'destination', None)}")