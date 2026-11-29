import os

from assistive.commands import CommandRouter
from assistive.llm_intent import LLMIntent


def test_diag():
    r = CommandRouter().parse("ਮੈਂ ਸੱਜੇ ਮੁੜਨਾ ਜਾਂ ਖੱਬੇ")
    print("\nRULES intent:", r.intent)
    print("MODEL available:", LLMIntent(env={**os.environ, "ASSISTIVE_LLM": "1"}).available)