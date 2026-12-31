"""Decide whether the site of a commit may be published (RFC-0017, Deployment).

`deploy.py pending` prints `publish=true` or `publish=false` for the output of a job. A case that waits for
the library is a normal state of `main` between two pull requests, so it is no error, but nothing is
published. `deploy.py order` fails if the published commit is not an ancestor of this one.
"""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

PENDING = Path(__file__).resolve().parents[2] / "fixtures/pending.json"


def publishable(pending: str) -> bool:
    return json.loads(pending)["cases"] == []


def in_order(comparison: str) -> bool:
    """`comparison` is what GitHub calls this commit relative to the published one."""
    return comparison in ("ahead", "identical")


def github(path: str, query: str) -> str:
    return subprocess.run(["gh", "api", path, "--jq", query], check=True, capture_output=True, text=True).stdout.strip()


def published_commit(site: str, now: str) -> str | None:
    """`now` keeps a cache from answering with an older file."""
    try:
        with urllib.request.urlopen(f"{site}data/build.json?{now}", timeout=30) as answer:
            return json.load(answer)["commit"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def order() -> int:
    repo, commit = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"]
    live = published_commit(github(f"repos/{repo}/pages", ".html_url"), os.environ["GITHUB_RUN_ID"])
    if live is None:
        print("nothing is published yet")
        return 0
    comparison = github(f"repos/{repo}/compare/{live}...{commit}", ".status")
    print(f"published: {live}, this commit is {comparison}")
    return 0 if in_order(comparison) else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["pending"]:
        print(f"publish={str(publishable(PENDING.read_text())).lower()}")
    elif sys.argv[1:] == ["order"]:
        sys.exit(order())
    else:
        sys.exit("usage: deploy.py pending|order")
