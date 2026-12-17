"""Print two separate queue measurements, never prompts or reply text."""

import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

gate = Path("/tmp/qwen-admission.json")
if gate.is_file():
    state = json.loads(gate.read_text())
    for key, label in [("active", "已放行"), ("waiting", "排队")]:
        row = state[key]
        print(f"入口{label}  长 {row['long']}  短 {row['short']}")
    print("上一次放行前的等待秒数（短、长）", state["last_wait_seconds_short_long"])
metrics = [
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "prefix_cache_hits_total",
    "external_prefix_cache_hits_total",
    "num_preemptions_total",
]
with build_opener(ProxyHandler({})).open(
    "http://127.0.0.1:8000/metrics", timeout=10
) as r:
    rows = r.read().decode().splitlines()
for key in metrics:
    values = [
        float(row.split()[-1])
        for row in rows
        if row.startswith(("vllm:" + key + "{", "vllm:" + key + " "))
    ]
    if values:
        value = f"{max(values):.2%}" if key.endswith("_perc") else str(int(sum(values)))
        print(f"vLLM {key}  {value}")
