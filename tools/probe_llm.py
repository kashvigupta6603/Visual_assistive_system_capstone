"""Test the language model on varied sentences, no mic. Run from proj: python tools/probe_llm.py
Prints intent, place, scene kind, latency and any error. Spends a little credit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from assistive.llm_intent import LLMIntent
from navigation.planner.graph_loader import GraphLoader

g = GraphLoader("navigation/maps").load_building("tiet", "csed")
places = [{"id": n.id, "name": n.name, "aliases": list(getattr(n, "aliases", []))[:4]} for n in g.nodes.values()]
ctx = {"places": places, "location": "Corridor", "navigating": True, "instruction": "Turn left",
       "last_destination": None, "asking_confirmation": False}
llm = LLMIntent()
print("available:", llm.available, "| model:", llm.model, "| effort:", llm.effort)
tests = [
    "ਮੈਨੂੰ ਲਾਇਬ੍ਰੇਰੀ ਦਾ ਰਸਤਾ ਦੱਸ", "ਕੀ ਮੇਰੇ ਸਾਹਮਣੇ ਕੋਈ ਟੇਬਲ ਹੈ", "ਮੈਨੂੰ ਪਹਿਲੀ ਮੰਜ਼ਿਲ 'ਤੇ ਜਾਣਾ ਹੈ",
    "ਮੈਂ ਸੱਜੇ ਜਾਵਾਂ ਕਿ ਖੱਬੇ", "ਮੈਨੂੰ ਡਰ ਲੱਗ ਰਿਹਾ ਕੁਝ ਟਕਰਾ ਨਾ ਜਾਵੇ", "ਇਹ ਕੌਣ ਖੜ੍ਹਾ ਹੈ",
    "ਇਸ ਸਾਈਨ ਤੇ ਕੀ ਲਿਖਿਆ", "ਮੈਨੂੰ ਲਿਫਟ ਕੋਲ ਲੈ ਜਾ", "which way should I turn",
    "मुझे रिसेप्शन ले चलो", "ਵਾਪਸ ਓਥੇ ਲੈ ਜਾ ਜਿੱਥੋਂ ਆਏ ਸੀ",
]
for t in tests:
    out = llm.interpret(t, ctx)
    print(f"\n{t}\n   -> {out}\n   [{llm.last_latency_ms} ms] err={llm.last_error}")