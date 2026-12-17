#!/usr/bin/env python3
"""Measure streaming text generation directly against a vLLM OpenAI-compatible server."""

import argparse
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def post(url, payload, timeout):
    # Send synthetic requests directly to the specified service, including on hosts with proxy env vars.
    opener = build_opener(ProxyHandler({}), NoRedirect())
    req = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        return opener.open(req, timeout=timeout)
    except HTTPError as exc:
        with exc:
            detail = exc.read(1024).decode(errors="replace")
        raise RuntimeError(f"{exc.code} from {url}: {detail}") from exc


@dataclass
class Stream:
    start: float
    first: float
    last: float
    end: float


def generate(base, args, prompt, gate):
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    gate.wait()
    start = time.perf_counter()
    first = last = usage = None
    done = False
    with post(base + "/v1/completions", payload, args.timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            if not data:
                continue
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"stream error: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            if any(choice.get("text") for choice in event.get("choices", [])):
                last = time.perf_counter()
                if first is None:
                    first = last
    end = time.perf_counter()
    if not done or first is None or not usage:
        raise RuntimeError(
            "incomplete stream: expected generated text, usage and [DONE]"
        )
    if (usage.get("prompt_tokens"), usage.get("completion_tokens")) != (
        len(prompt),
        args.output_tokens,
    ):
        raise RuntimeError(
            f"unexpected token counts: {usage}; expected {len(prompt)} input, {args.output_tokens} output"
        )
    return Stream(start, first, last, end)


def measure(base, args, vocab, clients, run_index):
    # Different IDs per request and repeat, to avoid exact prompt reuse on prefix-caching servers.
    rng = random.Random(f"vllm-benchmark/{clients}/{run_index}")
    prompts = [rng.choices(vocab, k=args.input_tokens) for _ in range(clients)]
    gate = threading.Barrier(clients, timeout=args.timeout)
    with ThreadPoolExecutor(max_workers=clients) as workers:
        try:
            futures = [
                workers.submit(generate, base, args, prompt, gate) for prompt in prompts
            ]
        except (RuntimeError, KeyboardInterrupt):
            gate.abort()
            raise
        rows = [f.result() for f in futures]
    wall = max(r.end for r in rows) - min(r.start for r in rows)
    # A text chunk can contain multiple tokens. Decode rate uses the first/last visible chunk.
    rates = [
        (args.output_tokens - 1) / (r.last - r.first) for r in rows if r.last > r.first
    ]
    overlap = max(sum(s.first <= r.first <= s.last for s in rows) for r in rows)
    return {
        "model": args.model,
        "concurrency": clients,
        "run": run_index,
        "input_tokens_per_request": args.input_tokens,
        "output_tokens_per_request": args.output_tokens,
        "wall_s": round(wall, 3),
        "total_output_tps": round(clients * args.output_tokens / wall, 2),
        "median_decode_tps": round(statistics.median(rates), 2)
        if args.output_tokens > 1 and len(rates) == clients
        else None,
        "median_ttft_ms": round(
            1000 * statistics.median(r.first - r.start for r in rows), 1
        ),
        "max_overlapping_output_streams": overlap,
    }


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8017",
        help="service root, optionally ending in /v1",
    )
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--input-tokens", type=positive, default=512)
    parser.add_argument("--output-tokens", type=positive, default=128)
    parser.add_argument("--concurrency", type=positive, nargs="+", default=[1])
    parser.add_argument("--repeat", type=positive, default=1)
    parser.add_argument(
        "--timeout", type=positive, default=180, help="socket timeout in seconds"
    )
    args = parser.parse_args()
    if args.input_tokens + args.output_tokens > 131072 or max(args.concurrency) > 8:
        parser.error("Use <= 131072 total tokens per request and <= 8 clients")
    base = args.base_url.rstrip("/").removesuffix("/v1")
    parts = urlsplit(base)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        parser.error(
            "expected an HTTP(S) service root URL without credentials, query or fragment"
        )
    sample = (
        " amber apple blue boat cloud drum eagle field grape hill island jade kite lake moon nest oak "
        "peach quilt rain snow train valley wind yard zebra bright copper garden hollow ivory north"
    )
    with post(
        base + "/tokenize",
        {"model": args.model, "prompt": sample, "add_special_tokens": False},
        args.timeout,
    ) as response:
        tokens = json.load(response)["tokens"]
    if not tokens or not all(isinstance(token, int) and token >= 0 for token in tokens):
        raise ValueError("server did not return a token ID vocabulary")
    for clients in args.concurrency:
        for run_index in range(1, args.repeat + 1):
            print(
                json.dumps(measure(base, args, tokens, clients, run_index)), flush=True
            )


if __name__ == "__main__":
    try:
        main()
    except (URLError, OSError, RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f"benchmark failed: {exc}")
