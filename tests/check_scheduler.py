"""Exercise the actual wrapper against the pinned original scheduler source."""

import argparse
import ast
import contextlib
from pathlib import Path
from threading import Lock
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Path to offloading/scheduler.py with deferred.patch applied",
    )
    args = parser.parse_args()
    names = {"_acquire_step", "_release_step", "update_state_after_alloc"}
    tree = ast.parse(args.source.read_text())
    funcs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if len(funcs) != 3 or not any(
        getattr(n, "attr", None) == "_update_alloc_and_pin"
        for f in funcs
        for n in ast.walk(f)
    ):
        raise ValueError("Expected the patched vLLM scheduler")
    ns = {"ExitStack": contextlib.ExitStack, "Request": object, "KVCacheBlocks": object}
    # Only exercise the three methods extracted from the trusted, pinned local fixture.
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "scheduler", "exec"), ns)  # noqa: S102
    engine = type("Engine", (), {name: ns[name] for name in names})()
    engine.manager = SimpleNamespace(lock=Lock())
    engine._step_region = None

    def prepare(request, blocks, num):
        if num:
            engine._acquire_step()
        if request == "err":
            raise ValueError()
        return num

    engine._update_alloc_and_pin = prepare
    for active in (False, True):
        for tokens in (0, 129472):
            for err in (False, True):
                if active:
                    engine._acquire_step()
                region = engine._step_region
                try:
                    result = engine.update_state_after_alloc(
                        "err" if err else "ok", None, tokens
                    )
                    if err or result != tokens:
                        raise AssertionError("Unexpected callback result")
                except ValueError:
                    if not err:
                        raise
                if (
                    engine._step_region is not region
                    or engine.manager.lock.locked() != active
                ):
                    raise AssertionError("Step lock ownership changed")
                engine._release_step()
    print("8 lock checks passed")


if __name__ == "__main__":
    main()
