from src.voice.voice_manager import DualLanguageVoiceManager


def main():
    voice = DualLanguageVoiceManager(
        hindi_model_path="models/vosk-model-small-hi-0.22",
        english_model_path="models/vosk-model-en-in-0.5",
        record_seconds=5
    )

    while True:
        print("\n==============================")
        print("Press ENTER to speak")
        input()

        result = voice.listen_and_parse()

        print("\nRAW TEXT:", result["raw_text"])
        print("LANGUAGE:", result["language"])
        print("INTENT:", result["intent"])
        print("EMOTION:", result["emotion"])
        print("EMOTION CONFIDENCE:", result["emotion_confidence"])
        print("EMOTION RELIABLE:", result["emotion_reliable"])
        print("USER STATE:", result["user_state"])
        print("NEEDS CLARIFICATION:", result["needs_clarification"])


if __name__ == "__main__":
    main()