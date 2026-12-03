"""Generate the same Punjabi sentence with many voices so YOU can listen and pick the best accent.
Run from proj:  python tools/tts_probe.py     Files: results/tts/<voice>__<model>.wav  (spends a few credits)"""
import base64
import os
import sys
import time
from pathlib import Path

from sarvamai import SarvamAI

key = os.environ.get("SARVAM_API_KEY") or sys.exit("SARVAM_API_KEY not set")
client = SarvamAI(api_subscription_key=key, timeout=15.0)
TEXT = "ਅੱਗੇ ਖੱਬੇ ਮੁੜੋ, ਫਿਰ ਦਸ ਮੀਟਰ ਸਿੱਧੇ ਚੱਲੋ। ਲੈਬ ਤਿੰਨ ਆ ਗਈ ਹੈ।"
VOICES = ["anand_pa_conversation", "anand_pa_customer", "harpreet_pa_narration", "jaspal_pa_banking",
          "anand", "priya", "ritu", "neha", "simran", "shubh", "roopa", "kavya", "pooja", "rahul"]
out = Path("results/tts")
out.mkdir(parents=True, exist_ok=True)
for model in ("bulbul:v3", "bulbul:v4-flash"):
    for v in VOICES:
        t0 = time.time()
        try:
            r = client.text_to_speech.convert(text=TEXT, language_code="pa-IN", speaker=v, model=model,
                                              output_audio_codec="wav", pace=0.95,
                                              request_options={"timeout_in_seconds": 15, "max_retries": 0})
            (out / f"{v}__{model.replace(':', '-')}.wav").write_bytes(base64.b64decode(r.audios[0]))
            print(f"OK   {v:<24} {model:<16} {round((time.time() - t0) * 1000):>5} ms")
        except Exception as e:                                          # noqa: BLE001
            print(f"FAIL {v:<24} {model:<16} {type(e).__name__}: {str(getattr(e, 'body', None) or e)[:90]}")
print("listen in results\\tts, then pick one")