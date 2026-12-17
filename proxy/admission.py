"""Local admission accounting. Estimates affect queue order only, never payloads."""

import ast
import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken
from aiohttp import web

ROUTES = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/chat/completions/batch",
}
LIMIT = 131072
BUDGET = 6 * LIMIT
LONG_SLOTS = 6
MAX_AGE = 20.0


def encoder(model=Path("/model")):
    tree = ast.parse((model / "tokenization_qwen4.py").read_text())
    pattern = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "pat_str" for t in n.targets)
    )
    ranks = {
        base64.b64decode(k): int(v)
        for k, v in (
            line.split()
            for line in (model / "tiktoken.model").read_bytes().splitlines()
            if line.strip()
        )
    }
    return tiktoken.Encoding(
        "qwen4-queue", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )


@dataclass(eq=False)
class Job:
    cost: int
    long: bool
    slots: int = 1
    prefilling: bool = True
    born: float = field(default_factory=time.monotonic)
    ready: asyncio.Event = field(default_factory=asyncio.Event)


# Measured A10 budgets. One large prefill can run alongside established streams.
GPU_BUDGET = 1740


def device_cost(job):
    # Empirical short-request allowance plus the indexer pages for all branches.
    if job.long:
        # A single prefill may require one extra checkpoint in all 31 groups.
        # The engine still makes the final allocation decision.
        return (312 if job.prefilling or job.slots != 1 else 281) * job.slots
    return 164 * job.slots + (job.cost + 1087) // 1088


def after_first_output(req, job, gate):
    # Ignore headers, keepalives and role-only events. Never change the stream.
    buf = bytearray()

    def feed(chunk):
        if len(buf) + len(chunk) > 65536:
            req.pop("long_prefill", None)
            return
        buf.extend(chunk)
        while b"\n" in buf:
            line, _, rest = buf.partition(b"\n")
            buf[:] = rest
            if not line.startswith(b"data:"):
                continue
            try:
                msg = json.loads(line[5:])
                choice = msg["choices"][0]
                delta = choice.get("delta") or {}
                if not (
                    choice.get("text")
                    or delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("tool_calls")
                ):
                    continue
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                continue
            req.pop("long_prefill", None)
            job.prefilling = False
            gate.schedule()
            return

    req["long_prefill"] = feed


class Gate:
    def __init__(self, status=None):
        self.wait = []
        self.active = []
        self.status = status
        self.enc = encoder()
        self.workers = asyncio.Semaphore(2)
        self.served = [0, 0]
        self.last = [0.0, 0.0]

    def estimate(self, raw):
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                return Job(LIMIT, True)
            n = max(1, min(8, int(data.get("n") or 1)))
            out = max(
                1,
                min(
                    LIMIT,
                    int(
                        data.get("max_completion_tokens")
                        or data.get("max_output_tokens")
                        or data.get("max_tokens")
                        or 4096
                    ),
                ),
            )
            prompt = data.get("prompt")
            if isinstance(prompt, list) and prompt and not isinstance(prompt[0], int):
                return Job(BUDGET, True, 8)
            if isinstance(prompt, list):
                size = len(prompt)
            else:

                def clean(x):
                    if isinstance(x, list):
                        return [clean(v) for v in x]
                    if isinstance(x, dict):
                        if x.get("type") in ("image", "image_url", "input_image"):
                            return None
                        return {k: clean(v) for k, v in x.items()}
                    return x

                text = json.dumps(
                    clean(data), ensure_ascii=False, separators=(",", ":")
                )
                size = 0
                for i in range(0, len(text), 4096):
                    size += len(self.enc.encode_ordinary(text[i : i + 4096]))
                    if size >= LIMIT:
                        break
            size += 1024 * (
                raw.count(b'"image_url"')
                + raw.count(b'"input_image"')
                + raw.count(b'"image"')
            )
            cost = min(BUDGET, n * min(LIMIT, size + out + 2048))
            return Job(cost, size >= 16384 or cost > 32768, n)
        except (ValueError, TypeError, OverflowError, RecursionError, UnicodeError):
            return Job(LIMIT, True)

    def next_job(self, now):
        free = BUDGET - sum(j.cost for j in self.active)
        slots = 8 - sum(j.slots for j in self.active)
        longs = sum(j.slots for j in self.active if j.long)
        available = GPU_BUDGET - sum(device_cost(j) for j in self.active)
        busy = any(j.long and j.prefilling for j in self.active)

        def fits(j):
            if j.cost > free or j.slots > slots:
                return False
            if j.long and (busy or longs + min(j.slots, LONG_SLOTS) > LONG_SLOTS):
                return False
            return not self.active or device_cost(j) <= available

        # Reserve the next opportunity for a job that waited at least 20 seconds.
        oldest = self.wait[0]
        if now - oldest.born >= MAX_AGE:
            return oldest if fits(oldest) else None
        return min(
            (j for j in self.wait if fits(j)), key=lambda j: j.long, default=None
        )

    def schedule(self):
        now = time.monotonic()
        while self.wait:
            job = self.next_job(now)
            if job is None:
                break
            self.wait.remove(job)
            self.active.append(job)
            self.served[job.long] += 1
            self.last[job.long] = round(now - job.born, 3)
            job.ready.set()
        if self.status:

            def counts(items):
                return {
                    k: sum(j.long == v for j in items)
                    for k, v in [("short", False), ("long", True)]
                }

            stats = {
                "active": counts(self.active),
                "waiting": counts(self.wait),
                "reserved": sum(j.cost for j in self.active),
                "admitted_short_long": self.served,
                "last_wait_seconds_short_long": self.last,
                "updated": time.time(),
            }
            try:
                tmp = self.status.with_suffix(".new")
                tmp.write_text(json.dumps(stats))
                tmp.replace(self.status)
            except OSError:
                logging.getLogger(__name__).exception("queue stats")

    @asynccontextmanager
    async def enter(self, job):
        self.wait.append(job)
        try:
            self.schedule()
            await job.ready.wait()
            yield
        finally:
            (self.wait if job in self.wait else self.active).remove(job)
            self.schedule()

    @web.middleware
    async def middleware(self, req, handler):
        if req.method != "POST" or req.path.rstrip("/") not in ROUTES:
            return await handler(req)
        if len(self.wait) >= 128:
            raise web.HTTPServiceUnavailable(
                headers={"Retry-After": "5"}, text="Inference queue full"
            )
        raw = await req.read()
        async with self.workers:
            job = await asyncio.to_thread(self.estimate, raw)
        if len(self.wait) >= 128:
            raise web.HTTPServiceUnavailable(
                headers={"Retry-After": "5"}, text="Inference queue full"
            )
        async with self.enter(job):
            if job.long:
                after_first_output(req, job, self)
            return await handler(req)
