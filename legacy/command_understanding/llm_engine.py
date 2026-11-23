import requests
from config import OLLAMA_URL, MODEL_NAME


def run_llm(prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )

    if response.status_code != 200:
        raise Exception("LLM request failed")

    return response.json()["response"]