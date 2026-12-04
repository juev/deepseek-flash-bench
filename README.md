# DeepSeek V4.1 Flash across providers

Scripts and recorded responses for the [published comparison](https://www.juev.org/2026/11/11/deepseek-flash-providers/) in Russian. The benchmark scripts are in [`src/`](src/). The [November archive](results/2026-11/) contains responses from DeepSeek, Ollama Cloud, OpenCode Go, OpenRouter, and Qwen Cloud on November 11–13, 2026. It includes retries, a direct-connection check, and a separate AIME run at two `reasoning_effort` settings.

The [Otari archive](results/2026-12-04-otari/) contains 995 requests from December 4, 2026. The EU gateway routed every request for `deepseek/deepseek-v4.1-flash-1017` to DeepInfra. The run used up to three concurrent requests and set `reasoning_effort` to `none` or `high` for the two reasoning modes.

## Recompute the results

Run this from the repository root with Python 3. No API keys are needed:

```sh
python3 src/analyze.py --results results/2026-11 --results results/2026-12-04-otari \
  speed long long_sess mmlu humaneval tools aime
```

The archives contain one JSONL record per request. Use `provider` and `key` to identify a provider and a test case. `ttft_s` measures time to the first reasoning, answer, or tool-call chunk. `total_s` records the full request duration, `out_tps` measures output tokens per second after the first chunk, and `usage` contains the provider's token counts. `humaneval_exec.jsonl` records the results of running the generated code against the tests.

The archive retains transport errors. The analysis uses the last record for each `provider` and `key` pair. To compare separate runs, repeat `--results` with another directory of JSONL files.

One Ollama response restated an AIME problem. Its archive record retains the extracted answer, score, and metrics.

## Rerun the benchmark

Download the exact dataset revisions from Hugging Face. The script checks the SHA-256 digest of each Parquet file:

```sh
export BENCH_DIR="$PWD/.local-run"
python3 src/download_datasets.py
```

Set the provider's API key in your environment and name the provider on the command line. For example, to run the speed suite through Otari in the EU:

```sh
uv run --with httpx,socksio,pandas,pyarrow python src/bench.py speed otari
```

The key variables are `DEEPSEEK_API_KEY`, `OLLAMA_API_KEY`, `OPENCODE_GO_API_KEY`, `OPENROUTER_API_KEY`, `QWENCLOUD_API_KEY`, and `OTARI_API_KEY`. The available suites are `speed`, `long`, `long_sess`, `mmlu`, `humaneval`, `tools`, and `aime`. Results go to `$BENCH_DIR/results`. Rerunning with the same `BENCH_DIR` skips completed requests.

The Otari adapter needs an EU key. It sends `deepseek/deepseek-v4.1-flash-1017` to `eu.api.otari.ai` and records `upstream` and `upstream_model` from the response headers. It runs up to three requests at a time and pauses the run on an authentication, billing, region, or rate-limit error.

After generating the `humaneval` responses, score them with Docker:

```sh
uv run --with pandas,pyarrow python src/run_humaneval.py
```

The scorer runs generated code in `python:3.13-slim` with networking disabled, a read-only root filesystem, a 1 GB memory limit, and a 15-second timeout per task. The analysis command reads these scores without running any generated code.

Dataset sources: [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024), and [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025). See the individual dataset cards for available license information.
