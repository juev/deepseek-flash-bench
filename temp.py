"""Does the provider honour temperature? Count distinct outputs at t=0 and t=1.5."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from providers import PROVIDERS, chat, make_client

c = make_client()
PROMPTS = {
    "rand": "Pick a random integer between 1 and 1000. Reply with the number only.",
    "story": "Write a 60-word story about a lighthouse keeper.",
}


def run(p):
    res = {}
    for pk, text in PROMPTS.items():
        for t in (0, 1.5):
            outs = []
            for _ in range(8):
                r = chat(c, p, [{"role": "user", "content": text}], thinking=False,
                         max_tokens=200, extra={"temperature": t})
                outs.append(r["content"].strip() if not r.get("error") else "ERR")
            res[f"{pk}@{t}"] = (len(set(outs)), outs[:3] if pk == "rand" else None)
    return p, res


with ThreadPoolExecutor(3) as ex:
    providers = sys.argv[1:] or [p for p in PROVIDERS if p != "otari"]
    for p, res in ex.map(run, providers):
        for k, (n, sample) in res.items():
            print(f"{p:12s} {k:10s} distinct={n}/8 {sample or ''}")
