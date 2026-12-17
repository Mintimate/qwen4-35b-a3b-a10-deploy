"""Exercise the proxy and clients over loopback without a real inference server."""

import asyncio
import json
import os
import re
import sys
import tempfile
import unittest.mock
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "proxy"), str(ROOT / "scripts")]
from types import SimpleNamespace

import admission
import bench
import six
import verify
from aiohttp import web
from aiohttp.test_utils import TestServer

import proxy

warnings.filterwarnings("ignore", category=web.NotAppKeyWarning)
model = Path(os.environ["MODEL_DIR"])
tokenizer = admission.encoder(model)
admission.encoder = lambda: tokenizer
hits = 0


async def handle(r):
    global hits
    if r.path == "/health":
        return web.Response(text="ok")
    if r.path == "/v1/models":
        return web.json_response(
            {"data": [{"id": verify.MODEL, "max_model_len": 131072}]}
        )
    if r.path == "/metrics":
        return web.Response(
            text="\n".join(
                f'vllm:{name}{{id="0"}} {hits if name == "prefix_cache_hits_total" else 0}'
                for name in [
                    "num_preemptions_total",
                    "kv_cache_usage_perc",
                    "prefix_cache_hits_total",
                    "external_prefix_cache_hits_total",
                    "num_requests_running",
                    "num_requests_waiting",
                ]
            )
        )
    obj = await r.json()
    if r.path == "/tokenize":
        if "messages" in obj:
            return web.json_response({"count": 130420})
        return web.json_response({"tokens": [42, 5, 6, 1, 2]})
    if r.path == "/v1/completions":
        size = len(obj["prompt"])
        if not obj.get("stream"):
            return web.json_response(
                {
                    "usage": {
                        "prompt_tokens": size,
                        "completion_tokens": obj["max_tokens"],
                    }
                }
            )
        first = {"text": "Hello"}
        n = obj["max_tokens"]
    elif r.path == "/v1/chat/completions":
        question = obj["messages"][-1]["content"]
        if not obj.get("stream"):
            answer = {"content": "95"}
            if "tools" in obj:
                answer = {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "id",
                            "function": {
                                "name": "lookup_depot",
                                "arguments": json.dumps({"depot_id": "WH-708"}),
                            },
                            "type": "function",
                        }
                    ],
                }
            elif len(obj["messages"]) > 1:
                answer = {"content": "37"}
            elif isinstance(question, list):
                answer = {"content": "blue yellow"}
            return web.json_response({"choices": [{"message": answer}]})
        codes = re.findall(r"has code (\d{4})", question)
        write = question.endswith(six.WRITE)
        if write:
            hits += 129472
        size = 130438 if write else 130420
        n = 384 if write else 16
        first = {"delta": {"content": codes[1] if write else " ".join(codes)}}
    else:
        return web.Response(status=404)
    stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await stream.prepare(r)
    for data in (
        {"choices": [first]},
        {"choices": [{"text": "x", "delta": {"content": "x"}}]},
        {"choices": [], "usage": {"prompt_tokens": size, "completion_tokens": n}},
    ):
        await stream.write(("data: " + json.dumps(data) + "\n\n").encode())
        if data.get("choices") == [first]:
            await asyncio.sleep(1 if n == 384 else 0.25)
    await stream.write(b"data: [DONE]\n\n")
    return stream


async def main():
    srv = web.Application()
    srv.router.add_route("*", "/{path:.*}", handle)
    with tempfile.TemporaryDirectory() as d:
        async with TestServer(srv) as backend:
            six.ENGINE = os.environ["BUDGET_UPSTREAM"] = str(
                backend.make_url("")
            ).rstrip("/")
            six.STATS = Path(d) / "queue.json"
            async with TestServer(proxy.app(six.STATS)) as service:
                base = six.GATE = str(service.make_url("")).rstrip("/")
                a = verify.Upstream(base, 30)
                for func in (
                    verify.quick,
                    verify.image,
                    verify.tools,
                    verify.full_window,
                ):
                    await asyncio.to_thread(func, a)
                    print("passed", func.__name__)
                args = SimpleNamespace(
                    input_tokens=512, output_tokens=768, model=verify.MODEL, timeout=15
                )
                report = await asyncio.to_thread(
                    bench.measure, base, args, [1, 2, 3, 4], 8, 1
                )
                print("passed short-stream probe")
                assert report["max_overlapping_output_streams"] == 8
                with unittest.mock.patch.object(six, "log"):
                    await asyncio.to_thread(six.main)
                print("PASS gate+mock")


asyncio.run(main())
