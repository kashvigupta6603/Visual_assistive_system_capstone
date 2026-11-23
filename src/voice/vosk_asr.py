import queue
import json
import sounddevice as sd

from vosk import Model, KaldiRecognizer


class VoskASR:

    def __init__(
        self,
        model_path="models/vosk-model-hi-0.22",
        sample_rate=16000
    ):

        self.sample_rate = sample_rate

        print("[INFO] Loading Vosk model...")

        self.model = Model(model_path)

        self.recognizer = KaldiRecognizer(
            self.model,
            self.sample_rate
        )

        self.audio_queue = queue.Queue()

        print("[INFO] Vosk ready.")

    def callback(self, indata, frames, time, status):

        if status:
            print(status)

        self.audio_queue.put(bytes(indata))

    def listen(self):

        print("\n🎤 Listening... Speak now.")

        final_text = ""

        with sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=8000,
            dtype='int16',
            channels=1,
            callback=self.callback
        ):

            while True:

                data = self.audio_queue.get()

                if self.recognizer.AcceptWaveform(data):

                    result = json.loads(
                        self.recognizer.Result()
                    )

                    text = result.get("text", "")

                    if text.strip() != "":

                        final_text = text
                        break

        print(f"\n[USER SAID]: {final_text}")

        return final_text