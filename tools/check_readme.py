"""Run the code of the README files and compare what it prints with the output shown on the page.

    python tools/check_readme.py              exact comparison, exit status 1 on any difference
    python tools/check_readme.py --tolerant   numbers may differ a little (another machine, another BLAS)

In a README, a ``python`` block that is followed directly by a ``text`` block
is a claim: "this code prints that".  The blocks of one file run in order in one
namespace.  Run the exact comparison on the machine on which the shown output
was produced whenever a README or a report format changes; training on another
machine does not give the same digits, which is what ``--tolerant`` is for.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
FILES = ("README.md", "README.zh-CN.md")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\s*$", re.S | re.M)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?%?")


def blocks(text: str) -> List[Tuple[str, str]]:
    """Fenced blocks of a markdown text as ``(language, body)``, in order."""
    return [(m.group(1), m.group(2)) for m in FENCE.finditer(text.replace("\r\n", "\n"))]


def run(path: Path) -> List[Tuple[int, List[str], Optional[List[str]]]]:
    """Execute the python blocks of ``path``; return ``(block index, printed lines, shown lines or None)``."""
    parts = blocks(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__readme__"}
    results = []
    for index, (language, body) in enumerate(parts):
        if language != "python":
            continue
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(body, f"{path.name} block {index}", "exec"), namespace)      # noqa: S102
        printed = buffer.getvalue().rstrip("\n").split("\n") if buffer.getvalue() else []
        shown = None
        if index + 1 < len(parts) and parts[index + 1][0] == "text":
            shown = parts[index + 1][1].rstrip("\n").split("\n")
        results.append((index, printed, shown))
    return results


def same_line(printed: str, shown: str, tolerant: bool) -> bool:
    """Exact equality, or the same text with every number within 25% + 0.02 when ``tolerant``."""
    if printed.rstrip() == shown.rstrip():
        return True
    if not tolerant or NUMBER.sub("#", printed.rstrip()) != NUMBER.sub("#", shown.rstrip()):
        return False
    one = [float(token.rstrip("%")) for token in NUMBER.findall(printed)]
    two = [float(token.rstrip("%")) for token in NUMBER.findall(shown)]
    return all(abs(a - b) <= 0.25 * max(abs(a), abs(b)) + 0.02 for a, b in zip(one, two))


def differences(path: Path, tolerant: bool = False) -> List[str]:
    """Human-readable differences between the shown and the printed output of ``path``."""
    found = []
    for index, printed, shown in run(path):
        if shown is None:
            if printed:
                found.append(f"{path.name} block {index} prints, but the page shows no output: {printed[0]!r}")
            continue
        if len(printed) != len(shown):
            found.append(f"{path.name} block {index}: {len(shown)} lines shown, {len(printed)} printed")
            continue
        for got, want in zip(printed, shown):
            if not same_line(got, want, tolerant):
                found.append(f"{path.name} block {index}:\n    shown   {want}\n    printed {got}")
    return found


def main(argv=None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    total = 0
    for name in FILES:
        found = differences(ROOT / name, tolerant="--tolerant" in arguments)
        total += len(found)
        print("\n".join(found) if found else f"{name}: the shown output is what the code prints")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
