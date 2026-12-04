import argparse
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

RESULT_DIRS = [Path(os.environ.get("BENCH_DIR", Path.home() / ".cache" / "llm-bench")) / "results"]
if compare_dir := os.environ.get("BENCH_COMPARE_DIR"):
    RESULT_DIRS.append(Path(compare_dir) / "results")


def load(suite):
    files = [directory / f"{suite}.jsonl" for directory in RESULT_DIRS]
    rows = [json.loads(line) for path in files if path.exists()
            for line in path.read_text().splitlines()]
    # last record per (provider,key) wins
    last = {}
    for r in rows:
        last[(r["provider"], r["key"])] = r
    return rows, list(last.values())


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def timing(suite, filt=lambda r: True):
    allrows, rows = load(suite)
    by = defaultdict(list)
    for r in rows:
        if filt(r):
            by[r["provider"]].append(r)
    errs = defaultdict(int)
    for r in allrows:
        if r.get("error"):
            errs[r["provider"]] += 1
    print(f"\n## {suite}: timing")
    print("provider     n  err  ttft_p50 ttft_p90  total_p50 total_p90  tps_p50 tps_p10  out_tok_p50")
    for p, rs in sorted(by.items()):
        ok = [r for r in rs if not r.get("error")]
        print(f"{p:12s}{len(ok):3d} {errs[p]:4d}  "
              f"{f(pct([r['ttft_s'] for r in ok], .5)):>8s} {f(pct([r['ttft_s'] for r in ok], .9)):>8s}  "
              f"{f(pct([r['total_s'] for r in ok], .5)):>9s} {f(pct([r['total_s'] for r in ok], .9)):>9s}  "
              f"{f(pct([r['out_tps'] for r in ok], .5), 0):>7s} {f(pct([r['out_tps'] for r in ok], .1), 0):>7s}  "
              f"{f(pct([(r['usage'] or {}).get('completion_tokens') for r in ok], .5), 0):>10s}")
    return by


def accuracy(suite, group=lambda r: ""):
    _, rows = load(suite)
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.get("error") or "ok" not in r:
            continue
        k = (r["provider"], group(r))
        acc[k][0] += bool(r["ok"])
        acc[k][1] += 1
    print(f"\n## {suite}: accuracy")
    for (p, g), (a, n) in sorted(acc.items()):
        print(f"{p:12s} {g:10s} {a:4d}/{n:<4d} {100 * a / n:5.1f}%")


def mmlu_agreement():
    _, rows = load("mmlu")
    picks = defaultdict(dict)  # (provider, run) -> qid -> pick
    for r in rows:
        if r.get("error"):
            continue
        _, qid, run = r["key"].split("-")
        picks[(r["provider"], run)][qid] = r.get("pick")
    keys = sorted(picks)
    print("\n## mmlu: pairwise agreement of picked letters (same question)")
    print(" " * 22 + "".join(f"{p[:10]+'/'+r:>16s}" for p, r in keys))
    for a in keys:
        line = f"{a[0][:12]+'/'+a[1]:22s}"
        for b in keys:
            common = set(picks[a]) & set(picks[b])
            same = sum(picks[a][q] == picks[b][q] for q in common)
            line += f"{100 * same / len(common) if common else 0:15.1f}%"
        print(line)


def usage_tokens(suite):
    _, rows = load(suite)
    print(f"\n## {suite}: prompt tokens per key equal across providers?")
    pt = defaultdict(dict)
    for r in rows:
        if r.get("usage"):
            pt[r["key"]][r["provider"]] = r["usage"].get("prompt_tokens")
    diff = sum(1 for v in pt.values() if len(set(v.values())) > 1 and len(v) > 1)
    print(f"keys={len(pt)} with differing prompt_tokens={diff}")
    for k, v in list(pt.items())[:3]:
        print(" ", k, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize archived benchmark results.")
    parser.add_argument("--results", action="append", type=Path,
                        help="Directory of JSONL results; repeat to compare separate runs.")
    parser.add_argument("suites", nargs="+",
                        choices=("speed", "long", "long_sess", "mmlu", "aime", "tools", "humaneval"))
    args = parser.parse_args()
    if args.results:
        RESULT_DIRS = args.results
    for s in args.suites:
        if s == "speed":
            timing("speed")
            usage_tokens("speed")
        elif s in ("long", "long_sess"):
            timing(s, lambda r: r["key"].endswith("cold"))
            print("(cold)")
            timing(s, lambda r: r["key"].endswith("warm"))
            print("(warm)")
            accuracy(s)
            _, rows = load(s)
            for r in sorted(rows, key=lambda r: (r["provider"], r["key"])):
                u = r.get("usage") or {}
                print(f"  {r['provider']:12s} {r['key']:16s} prompt={u.get('prompt_tokens')} "
                      f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
                      f"ttft={f(r.get('ttft_s'))} ok={r.get('ok')}")
        elif s == "mmlu":
            accuracy("mmlu", lambda r: r["key"].split("-")[-1])
            mmlu_agreement()
            timing("mmlu")
        elif s == "aime":
            accuracy("aime", lambda r: r["key"].split("-")[1])
            timing("aime")
            _, rows = load("aime")
            by = defaultdict(list)
            for r in rows:
                if r.get("usage"):
                    by[r["provider"]].append(r["finish"])
            for p, fs in by.items():
                print(p, {x: fs.count(x) for x in set(fs)})
        elif s == "tools":
            accuracy("tools", lambda r: r["key"].split("-")[-2])
            timing("tools")
        elif s == "humaneval":
            accuracy("humaneval_exec")
            timing("humaneval")
