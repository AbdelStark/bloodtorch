"""Compare two directories of traces: equal cases and inputs, and outputs within 1e-6 (RFC-0013).

Half-precision outputs must be equal, because their values are further apart than that.
"""

import sys
from pathlib import Path

import numpy as np

from fixtures import check_document, load
from trace_format import decode

ATOL = 1e-6


def values(tensor: dict) -> np.ndarray:
    data = decode(tensor).ravel()
    if tensor["dtype"] == "bf16":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(invalid="ignore"):  # Widening a signaling NaN sets the flag.
        return data.astype(np.float64)


def compare(want: dict, got: dict, atol: float = ATOL) -> list[str]:
    """Differences between two valid trace documents. The producer may differ."""
    problems = []
    if [(c["op"], c["case"], c["attrs"], c["inputs"]) for c in want["cases"]] != [
        (c["op"], c["case"], c["attrs"], c["inputs"]) for c in got["cases"]
    ]:
        return ["cases, attributes, or inputs differ"]
    for a, b in zip(want["cases"], got["cases"], strict=True):
        where = f"{a['op']}/{a['case']}"
        if [(t["name"], t["dtype"], t["shape"]) for t in a["outputs"]] != [
            (t["name"], t["dtype"], t["shape"]) for t in b["outputs"]
        ]:
            problems.append(f"{where}: names, dtypes, or shapes of the outputs differ")
            continue
        for t, u in zip(a["outputs"], b["outputs"], strict=True):
            x, y = values(t), values(u)
            limit = atol if t["dtype"] == "f32" else 0
            bad = np.flatnonzero(~np.isclose(x, y, rtol=0, atol=limit, equal_nan=True))
            if bad.size:
                i = bad[0]
                problems.append(f"{where}/{t['name']}[{i}]: {y[i]!r}, expected {x[i]!r}")
    return problems


def main(want: Path, got: Path) -> int:
    names = sorted(p.name for p in want.glob("*.json"))
    if not names or names != sorted(p.name for p in got.glob("*.json")):
        print(f"the directories hold different files, or none: {want}, {got}", file=sys.stderr)
        return 1
    problems = []
    for name in names:
        documents = load(want / name), load(got / name)
        found = [problem for document in documents for problem in check_document(document)] or compare(*documents)
        problems += [f"{name}: {problem}" for problem in found]
    print("\n".join(problems) or f"{len(names)} trace files agree within {ATOL}")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: compare_traces.py <expected directory> <actual directory>")
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
