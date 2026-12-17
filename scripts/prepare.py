"""Build a read-only overlay from the exact files in the pinned vLLM image."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path("/usr/local/lib/python3.14/dist-packages")
HUNK = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
QWEN = "vllm/models/qwen4_exp/nvidia"


def verify_model(model, manifest):
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    for path in model.rglob("*"):
        rel = path.relative_to(model)
        if rel.parts[0] == ".cache":
            continue
        if path.is_symlink() or (path.is_file() and str(rel) not in expected):
            raise ValueError(
                f"模型目录中存在未锁定的文件或链接 {rel}，请使用独立快照目录"
            )
    for name, digest in expected.items():
        with (model / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"模型文件 SHA-256 不匹配，未改写原文件 {name}")
    print(f"已核验 {len(expected)} 个模型文件", flush=True)


def apply_diff(patch, site, dest):
    """Apply the bundled unified diffs with exact positions, no offset or fuzz."""
    lines = patch.read_text().splitlines(keepends=True)
    cursor = 0
    touched = []
    while cursor < len(lines):
        header = lines[cursor].strip()
        name = header.removeprefix("--- a/")
        if (
            not name.startswith("vllm/")
            or ".." in Path(name).parts
            or lines[cursor + 1].strip() != "+++ b/" + name
        ):
            raise ValueError(f"补丁文件名异常 {header}")
        src = (site / name).read_text().splitlines(keepends=True)
        cursor += 2
        offset = 0
        hunks = 0
        while cursor < len(lines) and lines[cursor].startswith("@@"):
            match = HUNK.fullmatch(lines[cursor].rstrip())
            if not match:
                raise ValueError(f"无法解析 {patch.name} 的分块")
            old, removed, new, added = map(int, match.groups())
            cursor += 1
            before, after = [], []
            while cursor < len(lines) and not lines[cursor].startswith(("--- ", "@@")):
                row = lines[cursor]
                cursor += 1
                if row[0] not in " +-":
                    raise ValueError(f"无效的补丁行 {row!r}")
                if row[0] != "+":
                    before.append(row[1:])
                if row[0] != "-":
                    after.append(row[1:])
            i = old - 1 + offset
            if (
                i != new - 1
                or len(before) != removed
                or len(after) != added
                or src[i : i + removed] != before
            ):
                raise ValueError(f"补丁 {patch.name} 与镜像不匹配 {name} 第 {old} 行")
            src[i : i + removed] = after
            offset += added - removed
            hunks += 1
        if not hunks:
            raise ValueError(f"{name} 没有补丁块")
        body = "".join(src)
        compile(body, name, "exec")
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(body)
        touched.append(name)
    if not touched:
        raise ValueError(f"空补丁 {patch}")
    return touched


def build(model, site, dest, mode):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if {v for k, v in index.items() if k.startswith("mtp.")} != {
        "model-mtp.safetensors"
    }:
        raise ValueError("当前快照未使用预期的 MTP 分片")
    patch_names = ["embedding"]
    if mode == "tiered":
        patch_names += ["hi-gather", "hi-reclaim", "state", "deferred"]
        app = dest / "proxy"
        app.mkdir()
        for name in ("supervisor", "admission", "budget", "proxy"):
            src = ROOT / "proxy" / (name + ".py")
            compile(src.read_bytes(), str(src), "exec")
            shutil.copyfile(src, app / src.name)
    mounts = []
    for name in patch_names:
        mounts.extend(apply_diff(ROOT / "patches" / (name + ".patch"), site, dest))
    expected = 7 if mode == "tiered" else 1
    if len(set(mounts)) != expected:
        raise ValueError(f"需要修改 {expected} 份 vLLM 文件")
    mtp = QWEN + "/mtp.py"
    if not (site / mtp).is_file():
        raise ValueError("找不到镜像中的 mtp.py")
    src = model / "vllm-patch/mtp.py"
    compile(src.read_bytes(), str(src), "exec")
    shutil.copyfile(src, dest / mtp)
    mounts.append(mtp)
    for name in ("processor_config.json", "preprocessor_config.json"):
        config = json.loads((model / name).read_text())
        image = config["image_processor"] if name == "processor_config.json" else config
        image["size"] = {
            "shortest_edge": 65536,
            "longest_edge": 1048576 if mode == "tiered" else 589824,
        }
        (dest / name).write_text(json.dumps(config, indent=2) + "\n")
    (dest / "mounts").write_text("".join(f"{name}\n" for name in mounts))
    print(f"{mode} 已生成 {len(mounts)} 个 Python 挂载文件和两份图片配置")


if __name__ == "__main__":
    model = Path("/model")
    mode = sys.argv[1]
    if mode not in ("tiered", "gpu-kv"):
        raise SystemExit("需要 tiered 或 gpu-kv")
    verify_model(model, ROOT / "scripts/model.sha256")
    if mode == "tiered":
        sys.path.insert(0, str(ROOT / "proxy"))
        import admission

        import proxy

        if proxy.MAX_IMAGES != 4:
            raise ValueError("图像预算配置不匹配")
        admission.encoder().encode_ordinary("测试 Qwen4")
    build(model, SITE, Path("/output"), mode)
