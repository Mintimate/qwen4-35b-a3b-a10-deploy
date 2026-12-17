"""Offline checks for the scheduler, model validation and overlay builder."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "proxy"), str(ROOT / "scripts")]
import admission
import budget
import prepare
import verify

import proxy

FIXTURES = os.getenv("QWEN_FIXTURES")


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch.object(admission, "encoder", return_value=None):
            self.gate = admission.Gate()

    async def test_six_and_replacement(self):
        gate = self.gate
        jobs = [admission.Job(admission.LIMIT, True) for _ in range(7)]
        gate.wait.extend(jobs)
        gate.schedule()
        for i in range(6):
            self.assertEqual(gate.active, jobs[: i + 1])
            req = {}
            admission.after_first_output(req, jobs[i], gate)
            feed = req["long_prefill"]
            feed(b':ping\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n')
            feed(b'data: {"choices":[{"delta":{"con')
            self.assertTrue(jobs[i].prefilling)
            feed(b'tent":"ok"}}]}\n')
            self.assertNotIn("long_prefill", req)
        self.assertEqual(len(gate.active), 6)
        self.assertEqual(sum(map(admission.device_cost, gate.active)), 1686)
        short = admission.Job(2200, False)
        gate.wait.append(short)
        gate.schedule()
        self.assertEqual(gate.wait, [jobs[6], short])
        gate.active.remove(jobs[0])
        gate.schedule()
        self.assertTrue(short.ready.is_set())
        self.assertFalse(jobs[6].ready.is_set())
        gate.active.remove(short)
        gate.schedule()
        self.assertTrue(jobs[6].ready.is_set())

    async def test_cancel(self):
        gate = self.gate

        async def waiting():
            async with gate.enter(admission.Job(131072, True)):
                self.fail("Second prefill started too early")

        async with gate.enter(admission.Job(131072, True)):
            task = asyncio.create_task(waiting())
            await asyncio.sleep(0)
            self.assertEqual(len(gate.wait), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertFalse(gate.active or gate.wait)

    async def test_eight_short_requests(self):
        self.gate.wait = [admission.Job(3328, False) for _ in range(9)]
        self.gate.schedule()
        self.assertEqual(len(self.gate.active), 8)
        self.assertEqual(len(self.gate.wait), 1)
        self.assertFalse(
            self.gate.estimate(json.dumps({"prompt": [42] * 16383}).encode()).long
        )
        self.assertTrue(
            self.gate.estimate(json.dumps({"prompt": [42] * 16384}).encode()).long
        )

    async def test_images(self):
        plan = budget.plan_sizes([(512, 1024), (1024, 512), (2000, 2000), (256, 256)])
        self.assertLessEqual(sum(w * h // 1024 for w, h in plan), 1024)
        part = {"type": "image_url", "image_url": {"url": verify.color_card()}}
        self.assertTrue(await proxy.prepare({"messages": [part] * 4}, None, set()))
        with self.assertRaises(proxy.InputError):
            await proxy.prepare({"messages": [part] * 5}, None, set())


class PreparationTests(unittest.TestCase):
    def test_hash_guard(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            model = folder / "model"
            model.mkdir()
            file = model / "config.json"
            file.write_bytes(b"{}")
            hashes = folder / "manifest"
            hashes.write_text(hashlib.sha256(b"{}").hexdigest() + "  config.json\n")
            prepare.verify_model(model, hashes)
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                prepare.verify_model(model, hashes)

    def test_patch_context(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "vllm").mkdir()
            (root / "vllm/test.py").write_text("x = 2\n")
            patchfile = root / "change.patch"
            patchfile.write_text(
                "--- a/vllm/test.py\n+++ b/vllm/test.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 3\n"
            )
            with self.assertRaises(ValueError):
                prepare.apply_diff(patchfile, root, root / "out")

    @unittest.skipUnless(FIXTURES, "set QWEN_FIXTURES to check the real image overlay")
    def test_image_files(self):
        base = Path(FIXTURES)
        enc = admission.encoder(base / "model")
        self.assertTrue(enc.encode_ordinary("Qwen4"))
        for mode, count in [("gpu-kv", 2), ("tiered", 8)]:
            with tempfile.TemporaryDirectory() as d:
                dest = Path(d)
                prepare.build(base / "model", base, dest, mode)
                files = (dest / "mounts").read_text().splitlines()
                self.assertEqual(len(files), count)
                for name in files:
                    self.assertTrue((dest / name).is_file())
                    if name.endswith("scheduler.py"):
                        subprocess.run(
                            [
                                sys.executable,
                                str(ROOT / "tests/check_scheduler.py"),
                                str(dest / name),
                            ],
                            check=True,
                        )
