"""Qwen4 six-context probe. Run only inside the isolated A10 test container."""

import json
import random
import re
import threading
import time
from concurrent import futures
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

urlopen = build_opener(ProxyHandler({})).open

MODEL = "qwen4-35b-a3b"
ENGINE = "http://127.0.0.1:8001"
GATE = "http://127.0.0.1:8000"
STATS = Path("/tmp/qwen-admission.json")
CLOCK = time.perf_counter

ASK = "Return the three codes for POLARIS, JUNIPER and CEDAR in that order. Give only the codes."
WRITE = "First give only the four digit code for JUNIPER. Then print a long numbered list of observations. Include 200 items."


def log(kind, **data):
    print(json.dumps(dict(event=kind, **data)), flush=True)


def payload(text):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def req(url, data):
    return Request(
        url,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )


def metrics():
    wanted = (
        "prefix_cache_hits_total",
        "external_prefix_cache_hits_total",
        "num_preemptions_total",
        "kv_cache_usage_perc",
        "num_requests_running",
        "num_requests_waiting",
    )
    with urlopen(ENGINE + "/metrics", timeout=5) as r:
        text = r.read().decode()
    values = {}
    for name in wanted:
        found = [
            float(s.split()[-1])
            for s in text.splitlines()
            if s.startswith(("vllm:" + name + "{", "vllm:" + name + " "))
        ]
        if not found:
            raise RuntimeError("Missing metric " + name)
        values[name] = sum(found)
    return values


def document(seed, size=130420):
    count = round(size / 19)
    codes = [str(1000 + i * 2000 + seed) for i in range(3)]
    orig = ["7419", "3862", "9057"] if seed % 2 else ["6392", "1758", "4826"]
    for _ in range(5):
        rng = random.Random(seed)
        lines = [
            f"Observation {j}: station {rng.choice(['Oak', 'Hill', 'South', 'Lake'])} "
            f"recorded {rng.randint(5, 37)} degrees with sample index {rng.randint(100, 999)}."
            for j in range(count)
        ]
        for pos, name, code in zip(
            (count // 35, count // 2, count - 3), ("POLARIS", "JUNIPER", "CEDAR"), orig
        ):
            lines[pos] = f"The unique archive label {name} has code {code}."
        text = f"Archive {seed}. Read the following log.\n" + "\n".join(lines) + "\n"
        with urlopen(req(ENGINE + "/tokenize", payload(text + ASK)), timeout=135) as r:
            tokens = json.load(r)["count"]
        if abs(size - tokens) < 160:
            for old, new in zip(orig, codes):
                text = text.replace("has code " + old + ".", "has code " + new + ".")
            return text, codes
        count = round(count * size / tokens)
    raise RuntimeError("Could not fit prompt")


def batch(label, docs, write=False):
    length = len(docs)
    clients = length
    barrier = threading.Barrier(clients + 1, timeout=60)

    def one(i):
        text, codes = docs[i]
        prompt = text + (WRITE if write else ASK)
        body = payload(prompt)
        limit = 384 if write else 56
        body.update(
            stream=True,
            stream_options={"include_usage": True},
            temperature=0,
            max_tokens=limit,
            ignore_eos=write,
        )
        request = req(GATE + "/v1/chat/completions", body)
        barrier.wait()
        start = CLOCK()
        first = last = None
        usage, text, done = {}, "", False
        with urlopen(request, timeout=480) as stream:
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                message = json.loads(raw)
                if message.get("error"):
                    raise RuntimeError(message["error"])
                usage = message.get("usage") or usage
                if message.get("choices"):
                    part = message["choices"][0].get("delta", {}).get("content") or ""
                    if part:
                        last = CLOCK()
                        first = first or last
                        text += part
        end = CLOCK()
        num = usage.get("completion_tokens", 0)
        if not done or not first or num <= 0:
            raise RuntimeError(f"Incomplete stream {i}")
        numbers = re.findall("[0-9]{4}", text)
        ok = numbers[:1] == codes[1:2] if write else numbers == codes
        if not (130000 <= usage["prompt_tokens"] <= 131072 - limit):
            raise RuntimeError(f"Unexpected token count {usage}")
        if write and num != limit:
            raise RuntimeError(f"Output length {num} instead of {limit}")
        row = {
            "i": i,
            "prompt": usage["prompt_tokens"],
            "output": num,
            "first": round(first - start, 3),
            "total": round(end - start, 3),
            "ok": ok,
            "decode": round((num - 1) / (last - first), 2) if last > first else None,
        }
        log("stream", label=label, **row)
        return start, first, last, end, row

    before = metrics()
    samples = []
    with futures.ThreadPoolExecutor(clients) as pool:
        running = [pool.submit(one, i) for i in range(clients)]
        barrier.wait()
        while not all(r.done() for r in running):
            mm = metrics()
            active = json.loads(STATS.read_text())["active"]
            samples.append(
                [
                    mm["num_requests_running"],
                    mm["num_requests_waiting"],
                    100 * mm["kv_cache_usage_perc"],
                    active["long"],
                    active["short"],
                ]
            )
            time.sleep(0.2)
        rows = [r.result() for r in running]
    after = metrics()
    longs = rows[:length]
    wall = max(x[3] for x in longs) - min(x[0] for x in longs)

    def peak(streams):
        return max(sum(r[1] <= x[1] <= r[2] for r in streams) for x in streams)

    hits = after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"]
    external = (
        after["external_prefix_cache_hits_total"]
        - before["external_prefix_cache_hits_total"]
    )
    pre = after["num_preemptions_total"] - before["num_preemptions_total"]
    common = max(0, min(x[2] for x in longs) - max(x[1] for x in longs))
    log(
        "batch",
        label=label,
        peaks=dict(
            zip(
                [
                    "engine_active",
                    "engine_wait",
                    "kv_percent",
                    "gate_long",
                    "gate_short",
                ],
                map(max, zip(*samples)),
            )
        ),
        hits=hits,
        external=external,
        preemptions=pre,
        overlap_long=peak(longs),
        common_long=round(common, 3),
        wall_long=round(wall, 3),
        aggregate_long=round(sum(x[4]["output"] for x in longs) / wall, 2),
        correct=sum(x[4]["ok"] for x in longs),
    )
    if not all(x[4]["ok"] for x in longs) or pre:
        raise RuntimeError("编号校验失败或出现抢占，请核对上面的逐条记录")
    if write and (common <= 0 or hits + external < 6 * 129472):
        raise RuntimeError("六路没有同时出字或缓存复用不足，请核对缓存和负载")


def main():
    if not STATS.is_file():
        raise SystemExit("需要在分层缓存版容器内运行")
    state = json.loads(STATS.read_text())
    if any(
        state[key][kind] for key in ("active", "waiting") for kind in ("short", "long")
    ):
        raise SystemExit("服务有请求，请在空闲时测试")
    docs = [document(seed) for seed in range(301, 307)]
    batch("read6", docs)
    batch("write6", docs, write=True)


if __name__ == "__main__":
    main()
