"""AIME 2024+2025 on Ollama Cloud at fixed reasoning_effort levels.

usage: python aime_effort.py <effort>...   (none|low|medium|high|max)
Results are appended to results/aime_effort.jsonl; the baseline without
reasoning_effort is the ollama part of results/aime.jsonl.
"""
import re
import sys

import pandas as pd

from bench import DATA, last_boxed, run_jobs


def main(efforts):
    a24 = pd.read_parquet(DATA / "aime24.parquet")
    a25 = pd.read_parquet(DATA / "aime25.parquet")
    probs = [(f"24-{r.id}", r.problem, str(r.answer)) for r in a24.itertuples()] + \
            [(f"25-{r.problem_idx}", r.problem, str(r.answer)) for r in a25.itertuples()]
    jobs = []
    for eff in efforts:
        for pid, prob, ans in probs:
            msgs = [{"role": "user", "content":
                     f"{prob}\n\nPut the final answer, an integer, in \\boxed{{}}."}]

            def sc(r, ans=ans, eff=eff):
                b = last_boxed(r["content"])
                try:
                    ok = b is not None and int(re.sub(r"[^\d-]", "", b)) == int(ans)
                except ValueError:
                    ok = False
                return {"pick": b, "gold": ans, "ok": ok, "effort": eff}
            jobs.append((f"aime-{eff}-{pid}", msgs,
                         dict(thinking=True, max_tokens=32768,
                              extra={"reasoning_effort": eff}), sc))
    run_jobs("aime_effort", ["ollama"], jobs, workers=3)


if __name__ == "__main__":
    main(sys.argv[1:] or ["high", "max"])
