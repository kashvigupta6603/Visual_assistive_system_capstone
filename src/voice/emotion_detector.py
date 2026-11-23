import os
import wave
import tempfile
from typing import Dict, Any

import numpy as np
from funasr import AutoModel


class EmotionDetector:
    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self.model_name = "iic/emotion2vec_plus_base"

        # FunASR emotion2vec model
        self.model = AutoModel(model=self.model_name)

    def _write_temp_wav(self, audio: np.ndarray, sample_rate: int) -> str:
        audio = np.nan_to_num(audio)
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.close()

        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())

        return tmp.name

    def predict(self, audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        if audio is None or len(audio) == 0:
            return {
                "emotion": "unknown",
                "confidence": 0.0,
                "reliable": False,
            }

        if sample_rate != 16000:
            raise ValueError("emotion2vec_plus_base expects 16 kHz audio.")

        wav_path = self._write_temp_wav(audio, sample_rate)

        try:
            result = self.model.generate(
                wav_path,
                granularity="utterance",
                extract_embedding=False
            )
            result = self.model.generate(
    wav_path,
    granularity="utterance",
    extract_embedding=False
)

            print("\n================ EMOTION RAW OUTPUT ================")
            print(result)
            print("===================================================\n")

            # FunASR usually returns a list of dicts
            item = result[0] if isinstance(result, list) and len(result) > 0 else result

            labels = []
            scores = []

            if isinstance(item, dict):
                labels = item.get("labels", []) or []
                scores = item.get("scores", []) or []

            if not labels or not scores:
                return {
                    "emotion": "unknown",
                    "confidence": 0.0,
                    "reliable": False,
                }

            best_idx = int(np.argmax(scores))
            emotion = str(labels[best_idx]).lower()
            confidence = float(scores[best_idx])

            return {
                "emotion": emotion,
                "confidence": confidence,
                "reliable": confidence >= self.threshold,
            }

        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)