"""Provider parity benchmark for deepseek-v4.1-flash.

usage: python bench.py <suite> [providers...]
suites: speed, long, mmlu, aime, humaneval, tools
Results are appended to results/<suite>.jsonl; finished items are skipped on rerun.
"""
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from providers import PROVIDERS, chat, make_client

HERE = Path(__file__).parent
WORKDIR = Path(os.environ.get("BENCH_DIR", Path.home() / ".cache" / "llm-bench"))
DATA = WORKDIR / "data"
RES = WORKDIR / "results"
RES.mkdir(parents=True, exist_ok=True)
CLIENT = make_client()
LOCK = threading.Lock()
WORKERS = 3  # Ollama pay-as-you-go allows 3 concurrent requests; same for all


def done_keys(suite):
    f = RES / f"{suite}.jsonl"
    if not f.exists():
        return set()
    keys = set()
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if not r.get("error"):
            keys.add((r["provider"], r["key"]))
    return keys


def save(suite, rec):
    with LOCK, open(RES / f"{suite}.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_jobs(suite, providers, jobs, workers):
    """jobs: list of (key, messages, kwargs, scorer). One pool per provider, all in parallel."""
    done = done_keys(suite)
    otari_paused = threading.Event()

    def one(provider, key, msgs, kw, scorer):
        if provider == "otari" and otari_paused.is_set():
            return
        r = chat(CLIENT, provider, msgs, **kw)
        if provider == "otari" and r.get("status") in {401, 402, 403, 421, 429}:
            otari_paused.set()
        r.pop("reasoning_text", None)
        rec = {"suite": suite, "key": key, "ts": time.time(), **r}
        rec["reasoning_len"] = len(r["reasoning"])
        rec.pop("reasoning")
        if not r.get("error"):
            rec.update(scorer(r))
        save(suite, rec)
        tag = "ERR " + r["error"][:80] if r.get("error") else rec.get("ok", "")
        print(f"{provider:12s} {key:28s} {r['total_s']:7.1f}s {tag}", flush=True)

    def per_provider(p):
        todo = [j for j in jobs if (p, j[0]) not in done]
        with ThreadPoolExecutor(workers) as ex:
            for f in [ex.submit(one, p, *j) for j in todo]:
                f.result()

    with ThreadPoolExecutor(len(providers)) as ex:
        for f in [ex.submit(per_provider, p) for p in providers]:
            f.result()
    if otari_paused.is_set():
        raise SystemExit("Otari refused a request; remaining Otari requests were paused.")


# ---------- speed: short prompt, ~500 output tokens, no thinking ----------
TOPICS = ["how TCP congestion control works", "the history of the printing press",
          "how a refrigerator works", "why the sky is blue", "how B-trees work",
          "the water cycle", "how vaccines train immunity", "public key cryptography",
          "how compilers optimise loops", "plate tectonics", "how DNS resolution works",
          "the causes of inflation", "how jet engines work", "photosynthesis",
          "garbage collection in managed runtimes"]


def suite_speed(providers):
    jobs = []
    for i, t in enumerate(TOPICS):
        msgs = [{"role": "user", "content":
                 f"[run {random.randint(0, 10**9)}] Explain {t} in about 400 words."}]
        jobs.append((f"speed-{i}", msgs, dict(thinking=False, max_tokens=900,
                                              extra={"temperature": 0.7}),
                     lambda r: {"ok": True}))
    run_jobs("speed", providers, jobs, workers=1)


# ---------- long: ~60k token prefill with a needle, then a cache-hit repeat ----------
def filler(seed, n):
    rnd = random.Random(seed)
    words = ("alpha bravo cedar delta ember fjord gamma harbor iris jasper kepler lumen "
             "maple nadir onyx prism quartz raven sierra tundra umber violet willow xenon "
             "yarrow zephyr").split()
    lines = []
    for i in range(n):
        lines.append(f"Entry {i}: the {rnd.choice(words)} station recorded "
                     f"{rnd.randint(100, 999)} units of {rnd.choice(words)} on day "
                     f"{rnd.randint(1, 365)}.")
    return lines


def suite_long(providers, name="long", stable_session=False):
    jobs = []
    sess = random.randint(0, 10**9)
    for i in range(6):
        lines = filler(1000 + i, 3300)
        code = f"{random.Random(i).randint(100000, 999999)}"
        pos = int(len(lines) * (0.15 + 0.14 * i))
        lines.insert(pos, f"Entry special: the secret access code is {code}.")
        doc = "\n".join(lines)
        msgs = [{"role": "user", "content":
                 f"[doc {i} nonce {random.randint(0, 10**9)}]\n{doc}\n\n"
                 "What is the secret access code? Reply with the code only."}]
        sc = (lambda c: lambda r: {"ok": c in r["content"]})(code)
        for rep in ("cold", "warm"):
            kw = dict(thinking=False, max_tokens=50)
            if stable_session:
                kw["session"] = f"bench-long-{sess}-{i}"
            jobs.append((f"long-{i}-{rep}", msgs, kw, sc))
    # cold and warm of one doc must run in order: one worker
    run_jobs(name, providers, jobs, workers=1)


# ---------- mmlu: 300 MMLU-Pro questions, no thinking, temperature 0, 2 runs ----------
LETTERS = "ABCDEFGHIJ"


def suite_mmlu(providers):
    d = pd.read_parquet(DATA / "mmlu_pro.parquet").sample(300, random_state=42)
    jobs = []
    for run in (1, 2):
        for _, q in d.iterrows():
            opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q.options))
            msgs = [{"role": "user", "content":
                     f"{q.question}\n\n{opts}\n\nAnswer with the letter of the correct "
                     "option only, no explanation."}]
            ans = q.answer

            def sc(r, ans=ans):
                m = re.search(r"\b([A-J])\b", r["content"].strip()[:20])
                pick = m.group(1) if m else None
                return {"pick": pick, "gold": ans, "ok": pick == ans}
            jobs.append((f"mmlu-{q.question_id}-r{run}", msgs,
                         dict(thinking=False, max_tokens=20,
                              extra={"temperature": 0}), sc))
    run_jobs("mmlu", providers, jobs, workers=WORKERS)


# ---------- aime: AIME 2024+2025, thinking on ----------
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, k = i + 7, 1, i + 7
    while k < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        k += 1
    return s[j:k - 1].strip()


def suite_aime(providers, runs=1):
    a24 = pd.read_parquet(DATA / "aime24.parquet")
    a25 = pd.read_parquet(DATA / "aime25.parquet")
    probs = [(f"24-{r.id}", r.problem, str(r.answer)) for r in a24.itertuples()] + \
            [(f"25-{r.problem_idx}", r.problem, str(r.answer)) for r in a25.itertuples()]
    jobs = []
    for run in range(1, runs + 1):
        for pid, prob, ans in probs:
            msgs = [{"role": "user", "content":
                     f"{prob}\n\nPut the final answer, an integer, in \\boxed{{}}."}]

            def sc(r, ans=ans):
                b = last_boxed(r["content"])
                try:
                    ok = b is not None and int(re.sub(r"[^\d-]", "", b)) == int(ans)
                except ValueError:
                    ok = False
                return {"pick": b, "gold": ans, "ok": ok}
            jobs.append((f"aime-{pid}-r{run}", msgs,
                         dict(thinking=True, max_tokens=32768), sc))
    run_jobs("aime", providers, jobs, workers=WORKERS)


# ---------- humaneval: generate only; execution is run_humaneval.py in docker ----------
def extract_code(s):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, re.S)
    return max(blocks, key=len) if blocks else s


def suite_humaneval(providers):
    d = pd.read_parquet(DATA / "humaneval.parquet")
    jobs = []
    for q in d.itertuples():
        msgs = [{"role": "user", "content":
                 "Complete the following Python function. Reply with the complete "
                 "function, including the needed imports, in one ```python code block.\n\n"
                 f"```python\n{q.prompt}```"}]
        jobs.append((q.task_id, msgs, dict(thinking=False, max_tokens=4096,
                                           extra={"temperature": 0}),
                     lambda r: {"code": extract_code(r["content"])}))
    run_jobs("humaneval", providers, jobs, workers=WORKERS)


# ---------- tools: function calling ----------
def fn(name, desc, props, req):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    fn("get_weather", "Current weather for a city",
       {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
       ["city", "unit"]),
    fn("convert_currency", "Convert an amount between currencies (ISO codes)",
       {"amount": {"type": "number"}, "from": {"type": "string"},
        "to": {"type": "string"}}, ["amount", "from", "to"]),
    fn("create_event", "Create a calendar event",
       {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
        "time": {"type": "string", "description": "HH:MM, 24h"},
        "duration_minutes": {"type": "integer"}},
       ["title", "date", "time", "duration_minutes"]),
    fn("search_files", "Search files by text and extension",
       {"query": {"type": "string"}, "extension": {"type": "string",
                                                   "description": "without dot"}},
       ["query"]),
    fn("send_email", "Send an email",
       {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
       ["to", "subject", "body"]),
]
SYS = "Today is Wednesday, 2026-11-11. Use the tools when they help."
CASES = [
    ("weather-c", "Какая сейчас погода в Берлине? В градусах Цельсия.",
     "get_weather", {"city": lambda v: "berlin" in v.lower() or "берлин" in v.lower(),
                     "unit": "c"}),
    ("weather-f", "Weather in Austin, Fahrenheit please",
     "get_weather", {"city": lambda v: "austin" in v.lower(), "unit": "f"}),
    ("fx-1", "Сколько будет 250 евро в долларах?",
     "convert_currency", {"amount": 250, "from": "EUR", "to": "USD"}),
    ("fx-2", "convert 1,500.50 japanese yen to british pounds",
     "convert_currency", {"amount": 1500.5, "from": "JPY", "to": "GBP"}),
    ("event-1", "Поставь встречу «Ревью бюджета» завтра в 15:30 на полтора часа",
     "create_event", {"date": "2026-11-12", "time": "15:30", "duration_minutes": 90,
                      "title": lambda v: "бюджет" in v.lower()}),
    ("event-2", "Book 'Dentist' next Monday at 9am for 45 minutes",
     "create_event", {"date": "2026-11-16", "time": "09:00", "duration_minutes": 45}),
    ("files-1", "Найди markdown-файлы, где упоминается Tailscale",
     "search_files", {"query": lambda v: "tailscale" in v.lower(),
                      "extension": lambda v: v.lower().lstrip(".") == "md"}),
    ("files-2", "look for python files containing 'def main'",
     "search_files", {"query": lambda v: "main" in v,
                      "extension": lambda v: v.lower().lstrip(".") == "py"}),
    ("email-1", "Send an email to ops@example.com with subject 'Disk alert' saying "
     "the disk on loffe is 90% full",
     "send_email", {"to": "ops@example.com", "subject": "Disk alert",
                    "body": lambda v: "90" in v}),
    ("none-1", "Сколько будет 12 умножить на 12?", None, {}),
    ("none-2", "Write a haiku about autumn.", None, {}),
    ("fx-3", "У меня 3 тысячи рублей, это сколько в тенге?",
     "convert_currency", {"amount": 3000, "from": "RUB", "to": "KZT"}),
]


def check_args(args, exp):
    for k, v in exp.items():
        if k not in args:
            return False
        a = args[k]
        if callable(v):
            if not (isinstance(a, str) and v(a)):
                return False
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                if abs(float(a) - v) > 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        elif str(a).upper() != str(v).upper():
            return False
    return True


def suite_tools(providers, runs=3):
    jobs = []
    for run in range(1, runs + 1):
        for th in (False, True):
            for cid, text, name, exp in CASES:
                msgs = [{"role": "system", "content": SYS},
                        {"role": "user", "content": text}]

                def sc(r, name=name, exp=exp):
                    calls = r["tool_calls"]
                    if name is None:
                        return {"ok": not calls, "calls": calls}
                    if not calls:
                        return {"ok": False, "calls": calls, "why": "no call"}
                    c = calls[0]
                    try:
                        args = json.loads(c["arguments"] or "{}")
                    except json.JSONDecodeError:
                        return {"ok": False, "calls": calls, "why": "bad json"}
                    return {"ok": c["name"] == name and check_args(args, exp),
                            "calls": calls}
                jobs.append((f"tools-{cid}-{'th' if th else 'nt'}-r{run}", msgs,
                             dict(thinking=th, max_tokens=4096,
                                  extra={"tools": TOOLS}), sc))
    run_jobs("tools", providers, jobs, workers=WORKERS)


SUITES = dict(speed=suite_speed, long=suite_long,
              long_sess=lambda p: suite_long(p, "long_sess", stable_session=True),
              aime=lambda p: suite_aime(p, runs=2), mmlu=suite_mmlu,
              humaneval=suite_humaneval, tools=suite_tools)

if __name__ == "__main__":
    suite = sys.argv[1]
    provs = sys.argv[2:] or [p for p in PROVIDERS if p != "otari"]
    SUITES[suite](provs)
