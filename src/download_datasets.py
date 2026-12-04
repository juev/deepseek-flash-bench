"""Download the exact benchmark inputs and verify their SHA-256 digests."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DATASETS = {
    "mmlu_pro.parquet": (
        "TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "data/test-00000-of-00001.parquet",
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    ),
    "aime24.parquet": (
        "HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "data/train-00000-of-00001.parquet",
        "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf",
    ),
    "aime25.parquet": (
        "MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302",
        "data/train-00000-of-00001.parquet",
        "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d",
    ),
    "humaneval.parquet": (
        "openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
        "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    ),
}


def main():
    root = Path(os.environ.get("BENCH_DIR", Path.home() / ".cache" / "llm-bench"))
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, (repo, rev, path, digest) in DATASETS.items():
        target = data / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{target}: SHA-256 mismatch; existing file was left intact")
        else:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
            with urlopen(url, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise SystemExit(f"{url}: SHA-256 mismatch")
            with NamedTemporaryFile(dir=data, delete=False) as out:
                temp = Path(out.name)
                try:
                    out.write(content)
                    out.close()
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        print(f"{name}: verified")


if __name__ == "__main__":
    main()
