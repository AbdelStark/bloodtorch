"""Decide whether every active gate passed (RFC-0017, Failure modes).

GitHub treats a skipped job as passing, so branch protection requires the job that runs this script
and not the gates themselves. Usage: required.py <event name>, with toJSON(needs) in NEEDS.
"""

import json
import os
import sys

ACTIVE = {"isolation", "policy", "spec", "core"}
# Move a gate to ACTIVE in the change that adds its job.
NOT_YET_ACTIVE = {"parity": "v0.1-M2", "wasm": "v0.1-M2", "model": "v0.1-M4", "site": "v0.1-M5"}


def failures(event: str, needs: dict) -> list[str]:
    found = [f"{gate}: active, but not a dependency of this job" for gate in sorted(ACTIVE - needs.keys())]
    found += [f"{gate}: runs, but is not listed as active" for gate in sorted(needs.keys() - ACTIVE)]
    for gate, job in sorted(needs.items()):
        # Isolation compares a pull request with its base, so it has nothing to judge elsewhere.
        if gate == "isolation" and event != "pull_request" and job["result"] == "skipped":
            continue
        if job["result"] != "success":
            found.append(f"{gate}: {job['result']}")
    return found


if __name__ == "__main__":
    found = failures(sys.argv[1], json.loads(os.environ["NEEDS"]))
    print("\n".join(found) or "every active gate passed")
    print("not yet active: " + ", ".join(f"{gate} ({milestone})" for gate, milestone in NOT_YET_ACTIVE.items()))
    sys.exit(1 if found else 0)
