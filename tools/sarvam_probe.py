"""Probe Sarvam on recorded clips: all modes, with latency.
Run from proj:  python tools/sarvam_probe.py
Reads recordings/*.wav|m4a|mp3|webm. Writes results/sarvam_probe.csv. Spends credits."""
import csv, mimetypes, os, sys, time
from pathlib import Path

from sarvamai import SarvamAI

key = os.environ.get("SARVAM_API_KEY")
if not key:
    sys.exit("SARVAM_API_KEY is not set")
client = SarvamAI(api_subscription_key=key, timeout=15.0)
clips = sorted(p for p in Path("recordings").glob("*") if p.suffix.lower() in {".wav", ".m4a", ".mp3", ".webm"})
if not clips:
    sys.exit("no clips in recordings/")
Path("results").mkdir(exist_ok=True)
rows = []
for clip in clips:
    for mode in ("transcribe", "codemix", "translit"):
        t0 = time.time()
        try:
            with open(clip, "rb") as fh:
                r = client.speech_to_text.transcribe(
                    file=(clip.name, fh, mimetypes.guess_type(clip.name)[0] or "audio/wav"),
                    model="saaras:v4", mode=mode, language_code="pa-IN",
                    request_options={"timeout_in_seconds": 15, "max_retries": 0})
            out, err = (r.transcript or "").strip(), ""
        except Exception as e:
            out, err = "", f"{type(e).__name__}: {str(e)[:100]}"
        ms = round((time.time() - t0) * 1000)
        print(f"{clip.name:<22} {mode:<10} {ms:>5} ms  {out or err}")
        rows.append([clip.name, mode, ms, out, err])
with open("results/sarvam_probe.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["clip", "mode", "ms", "transcript", "error"]); w.writerows(rows)
print("saved results/sarvam_probe.csv")