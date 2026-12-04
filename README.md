# DeepSeek V4.1 Flash у разных провайдеров

Скрипты и ответы из статьи [«Одна модель, пять провайдеров»](https://www.juev.org/2026/11/11/deepseek-flash-providers/). В [`runs/2026-11/results`](runs/2026-11/results) лежат ответы DeepSeek, Ollama Cloud, OpenCode Go, OpenRouter и Qwen Cloud за 11–13 ноября 2026 года, включая повторные попытки, контрольные запросы напрямую и отдельный прогон AIME с разным `reasoning_effort`.

## Пересчитать результаты

Из корня репозитория, с Python 3 и без ключей API:

```sh
BENCH_DIR="$PWD/runs/2026-11" python3 analyze.py speed long long_sess mmlu humaneval tools aime
```

Результаты записаны в JSONL, по строке на запрос. Поля `provider` и `key` связывают ответ с провайдером и заданием. `ttft_s` измеряет время до первого фрагмента рассуждения, ответа или вызова инструмента. В `total_s` записано полное время запроса, в `out_tps` скорость вывода после первого фрагмента, в `usage` счётчики API.

Ошибки транспорта остаются в архиве. При пересчёте скрипт берёт последнюю запись по паре `provider`, `key`. В `humaneval_exec.jsonl` отдельно лежат результаты выполнения сгенерированного кода. Чтобы добавить к ноябрьскому архиву другой прогон, укажите его каталог в `BENCH_COMPARE_DIR`; в обоих каталогах должен быть подкаталог `results`.

Один ответ Ollama на AIME повторял текст задачи. В архиве для этой строки оставлены извлечённый ответ, оценка и метрики.

## Повторить запросы

Датасеты скачиваются с Hugging Face из фиксированных ревизий. Скрипт проверяет SHA‑256 каждого Parquet-файла:

```sh
export BENCH_DIR="$PWD/.local-run"
python3 download_datasets.py
```

Укажите API-ключ в окружении и выберите провайдера явно. Например, для Otari в EU:

```sh
uv run --with httpx,socksio,pandas,pyarrow python bench.py speed otari
```

Имена переменных: `DEEPSEEK_API_KEY`, `OLLAMA_API_KEY`, `OPENCODE_GO_API_KEY`, `OPENROUTER_API_KEY`, `QWENCLOUD_API_KEY`, `OTARI_API_KEY`. Наборы: `speed`, `long`, `long_sess`, `mmlu`, `humaneval`, `tools`, `aime`. Повторный запуск в том же `BENCH_DIR` пропускает уже завершённые запросы. Для Otari используйте EU-ключ: скрипт обращается к `eu.api.otari.ai` и запрашивает `deepseek/deepseek-v4.1-flash-1017`. `upstream` и `upstream_model` берутся из заголовков ответа. Запросы к Otari идут с параллельностью до трёх; на ошибке авторизации, оплаты или HTTP 429 запуск останавливается.

После набора `humaneval` выполните проверку через Docker:

```sh
uv run --with pandas,pyarrow python run_humaneval.py
```

Скрипт запускает код модели в `python:3.13-slim` без сети, с read-only корнем, лимитом памяти 1 ГБ и таймаутом 15 секунд на задачу. Команда анализа читает результаты проверки, не выполняя код ответов.

Источники входных данных: [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024), [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025). Условия использования каждого набора указаны у его источника, если опубликованы.
