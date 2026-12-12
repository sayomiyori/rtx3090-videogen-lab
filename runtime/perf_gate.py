#!/usr/bin/env python3
"""Static hot-path linter and fail-closed cuobjdump SASS spill gate.

Borrows directly from sfumato-ai/tela:
  - scripts/perf_lint.py (unannotated syncs, unbounded pin_memory/cudaHostRegister)
  - scripts/check_spills.py + PR #258 (fail-closed cuobjdump --dump-resource-usage
    and STL/LDL register spill check)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HOT_PATH_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "hot-sync",
        re.compile(r"\b(cudaDeviceSynchronize|cudaStreamSynchronize|torch\.cuda\.synchronize)\s*\("),
        "Synchronous barrier inside runtime path; annotate with `# perf-gate-ok: <why>` if intentional",
    ),
    (
        "unbounded-pin",
        re.compile(r"\b(cudaHostRegister|cudaHostAlloc|pin_memory\s*=\s*True|\.pin_memory\s*\(\s*\))"),
        "Host memory pinning requires a HostBudget/headroom guard or `# perf-gate-ok: <why>` annotation",
    ),
    (
        "hot-alloc-free",
        re.compile(r"\b(cudaMalloc|cudaFree)\s*\("),
        "Dynamic CUDA alloc/free inside kernel/loop path; preallocate stage pool or annotate",
    ),
)

SOURCE_EXTS = {".py", ".cu", ".cuh", ".cpp", ".hpp", ".h"}
SASS_OP_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")


def lint_sources(paths: List[Path]) -> Tuple[int, List[str]]:
    scanned = 0
    violations: List[str] = []
    for root in paths:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix in SOURCE_EXTS and "__pycache__" not in p.parts)
        for fp in files:
            if fp.resolve() == Path(__file__).resolve():
                continue
            scanned += 1
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines, start=1):
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "//")):
                    continue
                prev = lines[idx - 2] if idx > 1 else ""
                if "perf-gate-ok:" in line or "perf-gate-ok:" in prev or "perf-lint-ok:" in line:
                    continue
                for rule, rx, msg in HOT_PATH_RULES:
                    if rx.search(line):
                        violations.append(f"{fp}:{idx} [{rule}] {msg} :: {line.strip()}")
    if scanned == 0:
        violations.append("fail-closed: empty scan surface (0 source files matched)")
    return scanned, violations


def parse_sass_spills(sass_text: str) -> Dict[str, Tuple[int, int]]:
    spills: Dict[str, List[int]] = {}
    fn = None
    for line in sass_text.splitlines():
        if m := SASS_FUNC_RE.match(line):
            fn = m.group(1)
            spills.setdefault(fn, [0, 0])
        elif fn is not None and (m := SASS_OP_RE.search(line)):
            op = m.group(1).split(".", 1)[0]
            if op == "STL":
                spills[fn][0] += 1
            elif op == "LDL":
                spills[fn][1] += 1
    return {k: (v[0], v[1]) for k, v in spills.items() if v[0] or v[1]}


def check_cuobjdump_spills(targets: List[Path], cuobjdump: str = "cuobjdump") -> Tuple[int, List[str]]:
    exe = shutil.which(cuobjdump)
    if not exe:
        return 0, [f"fail-closed: '{cuobjdump}' not found on PATH"]
    findings: List[str] = []
    checked = 0
    for tgt in targets:
        res = subprocess.run([exe, "--dump-resource-usage", str(tgt)], capture_output=True, text=True)
        if res.returncode != 0:
            findings.append(f"fail-closed: {tgt} --dump-resource-usage rc={res.returncode}: {res.stderr.strip()}")
            continue
        sass = subprocess.run([exe, "--dump-sass", str(tgt)], capture_output=True, text=True)
        if sass.returncode != 0:
            findings.append(f"fail-closed: {tgt} --dump-sass rc={sass.returncode}: {sass.stderr.strip()}")
            continue
        checked += 1
        for fn, (stl, ldl) in parse_sass_spills(sass.stdout).items():
            findings.append(f"spill: {tgt.name} {fn} STL={stl} LDL={ldl}")
    if checked == 0 and not findings:
        findings.append("fail-closed: 0 ELF/CUDA objects inspected")
    return checked, findings


def main() -> int:
    ap = argparse.ArgumentParser(description="Static perf linter & fail-closed CUDA SASS spill gate.")
    ap.add_argument("--lint", nargs="+", type=Path, default=[])
    ap.add_argument("--cuobjdump", nargs="+", type=Path, default=[])
    args = ap.parse_args()

    rc = 0
    if args.lint:
        scanned, v = lint_sources(args.lint)
        print(f"[perf_gate:lint] scanned={scanned} violations={len(v)}")
        for item in v:
            print(" ", item)
        if v:
            rc = 1

    if args.cuobjdump:
        checked, findings = check_cuobjdump_spills(args.cuobjdump)
        print(f"[perf_gate:sass] checked={checked} findings={len(findings)}")
        for item in findings:
            print(" ", item)
        if findings:
            rc = 1

    if not args.lint and not args.cuobjdump:
        ap.print_help()
        return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
