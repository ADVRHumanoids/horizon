#!/usr/bin/env python3
"""Audit a CMake Makefiles/Ninja build configured with compile commands enabled."""
import argparse
import json
from pathlib import Path
import shlex

DEVICE_SOURCES = {"kokkos_collision.cpp", "device_collision.cpp", "benchmarkCollisionAccumulation.cpp"}


def check(build):
    rows = json.loads((build / "compile_commands.json").read_text())
    device = []
    for row in rows:
        argv = row.get("arguments") or shlex.split(row["command"])
        compilers = [Path(arg).name for arg in argv if Path(arg).name in {"nvcc", "nvcc_wrapper"}]
        source = Path(row["file"])
        if compilers:
            if source.name not in DEVICE_SOURCES:
                raise RuntimeError(f"host source routed through CUDA compiler: {source}")
            device.append(source.name)
        elif source.name not in DEVICE_SOURCES:
            if any(arg.startswith(("-arch=sm_", "--host-only", "-extended-lambda")) for arg in argv):
                raise RuntimeError(f"CUDA flags leaked into host compilation: {source}")
    # compile_commands alone does not show RULE_LAUNCH_COMPILE/LINK prefixes.
    for pattern in ("CMakeFiles/**/build.make", "tests/CMakeFiles/**/build.make", "build.ninja", "CMakeFiles/rules.ninja"):
        for path in build.glob(pattern):
            if "kokkos_launch_compiler" in path.read_text():
                raise RuntimeError(f"Kokkos global/target compiler launcher remains: {path}")
    for path in build.rglob("link.txt"):
        argv = shlex.split(path.read_text())
        if any(Path(arg).name in {"nvcc", "nvcc_wrapper", "nvlink"} for arg in argv):
            raise RuntimeError(f"host link routed through CUDA compiler: {path}")
    print(f"{build}: {len(rows)-len(device)} host units; CUDA units: {', '.join(device) or 'none'}; host links verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    check(args.build)


if __name__ == "__main__":
    main()
