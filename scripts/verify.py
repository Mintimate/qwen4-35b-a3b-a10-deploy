#!/usr/bin/env python3
"""Probe the Qwen4 A10 vLLM upstream using only Python's standard library."""

import argparse
import base64
import json
import re
import struct
import sys
import time
import zlib
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "qwen4-35b-a3b"
WINDOW = 131072


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Upstream:
    def __init__(self, url, timeout):
        self.url = url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.client = build_opener(ProxyHandler({}))

    def request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(
            self.url + path, data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with self.client.open(req, timeout=self.timeout) as response:
                require(
                    response.status == 200, f"{path} returned HTTP {response.status}"
                )
                return None if path == "/health" else json.load(response)
        except HTTPError as error:
            detail = error.read(512).decode(errors="replace")
            raise ValueError(f"{path} returned HTTP {error.code}: {detail}") from error

    def chat(self, messages, **options):
        body = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        }
        return self.request("/v1/chat/completions", body)["choices"][0]["message"]


def quick(api):
    api.request("/health")
    models = api.request("/v1/models")["data"]
    require(
        any(m.get("id") == MODEL and m.get("max_model_len") == WINDOW for m in models),
        f"expected {MODEL} with max_model_len={WINDOW}",
    )
    reply = api.chat(
        [
            {
                "role": "user",
                "content": "What is 37 + 58? Reply with digits only.",
            }
        ]
    )
    require(
        (reply.get("content") or "").strip().rstrip(".。") == "95",
        "unexpected text answer",
    )


def full_window(api):
    seed = api.request(
        "/tokenize",
        {
            "model": MODEL,
            "prompt": "The river flows through the valley.",
            "add_special_tokens": False,
        },
    )["tokens"]
    require(seed and all(type(t) is int and t >= 0 for t in seed), "expected token IDs")
    output = 128
    n = WINDOW - output
    ids = (seed * ((n + len(seed) - 1) // len(seed)))[:n]
    body = {
        "model": MODEL,
        "prompt": ids,
        "temperature": 0,
        "max_tokens": output,
        "ignore_eos": True,
    }
    usage = api.request("/v1/completions", body)["usage"]
    counts = usage["prompt_tokens"], usage["completion_tokens"]
    require(counts == (n, output), f"expected {(n, output)} tokens, got {counts}")


def color_card():
    # An actual RGB PNG. The question does not give away the left/right colors.
    def chunk(kind, payload):
        crc = zlib.crc32(kind + payload)
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    h = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes((0, 0, 255)) * 128 + bytes((255, 255, 0)) * 128
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", h)
        + chunk(b"IDAT", zlib.compress(row * 256))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image(api):
    prompt = [
        {"type": "image_url", "image_url": {"url": color_card()}},
        {
            "type": "text",
            "text": "Name the left and right colors in that order. Only two English color words.",
        },
    ]
    reply = api.chat([{"role": "user", "content": prompt}])
    words = re.findall(r"[a-z]+", (reply.get("content") or "").lower())
    require(words == ["blue", "yellow"], f"expected blue then yellow, got {words}")


def tools(api):
    name = "lookup_depot"
    messages = [
        {
            "role": "user",
            "content": "Call lookup_depot for WH-708. Answer only with the returned slot count.",
        }
    ]
    schema = {
        "type": "object",
        "properties": {"depot_id": {"type": "string"}},
        "required": ["depot_id"],
    }
    available = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "Look up free slots in a depot.",
                "parameters": schema,
            },
        }
    ]
    assistant = api.chat(messages, tools=available, tool_choice="auto")
    calls = assistant.get("tool_calls") or []
    require(len(calls) == 1, "expected one structured tool call")
    call = calls[0]
    require(
        call.get("type") == "function"
        and call.get("id")
        and call["function"]["name"] == name,
        "expected lookup_depot with a call ID",
    )
    require(
        json.loads(call["function"]["arguments"]) == {"depot_id": "WH-708"},
        "incorrect tool arguments",
    )
    # Only the local fixture supplies a result. Never dispatch a model-selected function.
    messages += [
        {"role": "assistant", "content": assistant.get("content"), "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"], "content": '{"free_slots":37}'},
    ]
    followup = api.chat(messages)
    require(not followup.get("tool_calls"), "unexpected additional tool call")
    require(
        (followup.get("content") or "").strip().rstrip(".。") == "37",
        "tool result was not returned correctly",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8017",
        help="upstream URL (optional /v1 suffix)",
    )
    parser.add_argument(
        "--timeout", type=int, default=180, help="HTTP timeout in seconds"
    )
    parser.add_argument(
        "--wait", type=int, default=0, help="seconds to wait for /health before testing"
    )
    parser.add_argument(
        "--image", action="store_true", help="submit a synthetic 256 × 256 color card"
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="verify automatic selection and a local mock-tool roundtrip",
    )
    parser.add_argument(
        "--full-window",
        action="store_true",
        help="submit 130,944 input IDs and request 128 output tokens",
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    api = Upstream(args.base_url, args.timeout)
    if args.wait:
        deadline = time.monotonic() + args.wait
        readiness = Upstream(args.base_url, 5)
        while True:
            try:
                readiness.request("/health")
                break
            except (OSError, ValueError) as exc:
                if time.monotonic() >= deadline:
                    print(f"FAIL readiness: {exc}", file=sys.stderr)
                    return 1
                time.sleep(3)
    for check, enabled in (
        (quick, True),
        (image, args.image),
        (tools, args.tools),
        (full_window, args.full_window),
    ):
        if enabled:
            start = time.monotonic()
            try:
                check(api)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                print(f"FAIL {check.__name__}: {error}", file=sys.stderr)
                return 1
            print(
                f"PASS {check.__name__} ({time.monotonic() - start:.2f}s wall)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
