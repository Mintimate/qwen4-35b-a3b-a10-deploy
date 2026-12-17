"""Exercise the real Bash entry point with local CLI doubles, no GPU or Docker needed."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = r"""
import json,os,sys
from pathlib import Path
cmd, *args=sys.argv
tool=Path(cmd).name
state=Path(os.environ["TEST_STATE"])
db=json.loads(state.read_text())
def value(flag): return args[args.index(flag)+1]
if tool=="hf":
    if "--help" not in args:
        assert value("--revision")=="0ac5aee7779a5e2b0577361c0d7037beb6a22cd5"
        path=Path(value("--local-dir"))
        path.mkdir(parents=True)
        (path/"model.safetensors.index.json").write_text("fixture")
elif tool in ("curl","flock","nvidia-smi"): pass
elif tool=="df": print("fake 50000000 0 50000000 0% /")
elif tool=="mv":
    Path(args[-2]).rename(args[-1])
elif args[0]=="info":
    print("linux/x86_64")
elif args[0]=="image":
    pass
elif args[0]=="container":
    for key, item in db.items(): print(key,item["name"])
elif args[0]=="run":
    if value("--entrypoint")=="nvidia-smi":
        print("NVIDIA A10, 23028 MiB, "+os.getenv("FREE_MIB","22976")+" MiB")
    else:
        assert "--user" in args and value("--network")=="none"
        dest=next(s for s in args if "dst=/output" in s).split("src=")[1].split(",")[0]
        out=Path(dest)
        (out/"vllm").mkdir()
        (out/"vllm/test.py").write_text("test")
        (out/"mounts").write_text("vllm/test.py\n")
elif args[0]=="create":
    labels = dict(args[i+1].split("=",1) for i,t in enumerate(args) if t=="--label")
    key=f"{len(db)+1:016x}"[::-1]*4
    db[key]=dict(name=value("--name"),labels=labels,run=False,args=args)
    print(key)
elif args[0]=="inspect":
    item=db[args[-1]]
    fmt=value("--format")
    if "Labels" in fmt: print(item["labels"].get(fmt.split('"')[1],""))
    elif "Running" in fmt: print(str(item["run"]).lower())
    else: print("/"+item["name"])
elif args[0]=="rename":
    assert all(item["name"]!=args[-1] for item in db.values())
    db[args[1]]["name"]=args[-1]
elif args[0] in ("start","stop"):
    db[args[-1]]["run"]=args[0]=="start"
elif args[0]=="exec":
    item=db[args[2]]
    assert item["run"]
    if os.getenv("FAIL_MODE")==item["labels"].get("org.qwen4-a10.mode"): sys.exit(3)
elif args[0] in ("logs","update"): pass
else: raise AssertionError(args)
state.write_text(json.dumps(db))
"""


class DeployTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.state = root / "state"
        self.state.write_text("{}")
        self.env = {
            "PATH": str(root) + ":/usr/bin:/bin",
            "TEST_STATE": str(self.state),
            "DATA_DIR": str(root / "data dir"),
            "CONTAINER_NAME": "test-a10",
        }
        for name in ("hf", "docker", "flock", "curl", "mv", "df", "nvidia-smi"):
            fake = root / name
            fake.write_text(f"#!{sys.executable}\n" + FAKE)
            fake.chmod(0o755)

    def cli(self, *args, success=True, **env):
        result = subprocess.run(
            ["bash", str(ROOT / "deploy.sh"), *args],
            env={**self.env, **env},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return json.loads(self.state.read_text())

    def test_busy_card(self):
        self.assertEqual(self.cli("up", success=False, FREE_MIB="490"), {})

    def test_lifecycle(self):
        db = self.cli("up")
        a = next(iter(db))
        args = db[a]["args"]
        self.assertIn("127.0.0.1:8017:8000", args)
        self.assertIn("1960837120", args)
        self.assertIn("/opt/qwen-proxy/supervisor.py", args)
        self.assertNotIn("--disable-prefix-caching", args)
        for flag in (
            "--kv-transfer-config",
            "--attention-config",
            "--limit-mm-per-prompt",
            "--mm-processor-kwargs",
        ):
            json.loads(args[args.index(flag) + 1])
        self.assertEqual(db, self.cli("up"))
        self.assertEqual(db, self.cli("up", success=False, DEPLOY_MODE="gpu-kv"))
        changed = self.cli("switch", "gpu-kv")
        b = next(i for i in changed if i != a)
        self.assertFalse(changed[a]["run"])
        self.assertIn("2280000000", changed[b]["args"])
        self.assertIn("--disable-prefix-caching", changed[b]["args"])
        self.assertNotIn("--kv-transfer-config", changed[b]["args"])
        restored = self.cli("rollback")
        self.assertEqual(restored[a], db[a])
        self.assertFalse(restored[b]["run"])
        self.assertFalse(self.cli("stop")[a]["run"])
        self.assertTrue(self.cli("start")[a]["run"])

    def test_failure_restores_only_owned_service(self):
        db = self.cli("up")
        a = next(iter(db))
        result = self.cli("switch", "gpu-kv", FAIL_MODE="gpu-kv", success=False)
        self.assertEqual(db[a], result[a])
        self.assertEqual(sum(v["run"] for v in result.values()), 1)
        result[a]["labels"] = {}
        self.state.write_text(json.dumps(result))
        self.assertEqual(result, self.cli("stop", success=False))
        self.assertEqual(result, self.cli("up", success=False))
