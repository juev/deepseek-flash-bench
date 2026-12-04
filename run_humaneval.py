"""Execute HumanEval completions from results/humaneval.jsonl inside a sandboxed container."""
import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
WORKDIR = Path(os.environ.get("BENCH_DIR", Path.home() / ".cache" / "llm-bench"))
DATA = WORKDIR / "data"
RES = WORKDIR / "results"
WORK = WORKDIR / "he_work"

HARNESS = r'''
import json, os, subprocess, sys
out = {}
for f in sorted(os.listdir("/w/progs")):
    try:
        p = subprocess.run([sys.executable, "/w/progs/" + f], capture_output=True,
                           timeout=15, cwd="/tmp")
        out[f] = [p.returncode == 0, p.stderr.decode(errors="replace")[-300:]]
    except subprocess.TimeoutExpired:
        out[f] = [False, "timeout"]
print(json.dumps(out))
'''


def program(prompt, code, test, entry):
    imports = "\n".join(l for l in prompt.splitlines()
                        if l.startswith(("import ", "from ")))
    body = code if f"def {entry}" in code else prompt + code
    return f"{imports}\n{body}\n\n{test}\n\ncheck({entry})\n"


def main():
    he = {r.task_id: r for r in pd.read_parquet(DATA / "humaneval.parquet").itertuples()}
    last = {}
    for l in (RES / "humaneval.jsonl").read_text().splitlines():
        r = json.loads(l)
        if not r.get("error"):
            last[(r["provider"], r["key"])] = r
    progs = WORK / "progs"
    progs.mkdir(parents=True, exist_ok=True)
    for old in progs.iterdir():
        old.unlink()
    names = {}
    for (p, k), r in last.items():
        q = he[k]
        n = f"{p}__{k.replace('/', '_')}.py"
        (progs / n).write_text(program(q.prompt, r.get("code", ""), q.test, q.entry_point))
        names[n] = (p, k)
    (WORK / "harness.py").write_text(HARNESS)
    cmd = ["docker", "run", "--rm", "--network", "none", "--read-only",
           "--tmpfs", "/tmp:size=64m", "--memory", "1g", "--pids-limit", "256",
           "--cpus", "4", "-v", f"{WORK}:/w:ro", "python:3.13-slim",
           "python", "/w/harness.py"]
    t = time.time()
    res = json.loads(subprocess.run(cmd, capture_output=True, check=True,
                                    text=True).stdout)
    with open(RES / "humaneval_exec.jsonl", "w") as f:
        for n, (ok, err) in res.items():
            p, k = names[n]
            f.write(json.dumps({"provider": p, "key": k, "ok": ok, "err": err}) + "\n")
    print(f"executed {len(res)} programs in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
