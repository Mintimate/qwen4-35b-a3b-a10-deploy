"""Keep the vLLM worker and its visual-budget HTTP entrypoint in one container."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

children = []
stopping = False


def request_stop(signum, frame):
    global stopping
    stopping = True


for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, request_stop)

code = 0
try:
    for command in (
        ["vllm", "serve", *sys.argv[1:]],
        [sys.executable, "-B", str(Path(__file__).with_name("proxy.py"))],
    ):
        if stopping:
            break
        children.append(subprocess.Popen(command, start_new_session=True))
    while not stopping:
        ended = next((p for p in children if p.poll() is not None), None)
        if ended is not None:
            code = ended.returncode or 1
            break
        time.sleep(0.3)
finally:
    for sig, wait in ((signal.SIGTERM, 8), (signal.SIGKILL, 1)):
        for p in children:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + wait
        for p in children:
            try:
                p.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
sys.exit(code)
