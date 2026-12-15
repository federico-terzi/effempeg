"""Decide whether this push needs new binaries, using only the checked-out Git history."""

import json
import os
import re
import subprocess
import tomllib

from configure import CONFIGURATIONS

MANIFEST = "effempeg-sys/Cargo.toml"
MATRIX = {
    "configuration": list(CONFIGURATIONS),
    "platform": [
        dict(runner="windows-2022", arch="x86_64", target="x86_64-pc-windows-msvc"),
        dict(runner="macos-15-intel", arch="x86_64", target="x86_64-apple-darwin"),
        dict(runner="macos-26", arch="arm64", target="aarch64-apple-darwin"),
    ],
}
NATIVE_INPUTS = [
    "FFmpeg", ".gitmodules", "patches", "configure.py", "vendor",
    "effempeg-sys-bindgen", ".github/workflows/build-ffmpeg.yml", "ci/plan.py",
]


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def version(ref):
    return tomllib.loads(git("show", f"{ref}:{MANIFEST}"))["package"]["version"]


def plan(event, ref, before, request_prerelease):
    main_push = event == "push" and ref == "refs/heads/main"
    manual = event == "workflow_dispatch" and request_prerelease
    current = version("HEAD")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?", current):
        raise ValueError(f"Expected a release or prerelease version, got {current}")
    if manual and (not ref.startswith("refs/heads/") or "-" not in current):
        raise ValueError("Select a branch with a prerelease version such as 6.1.2-rc.1")

    tag = f"effempeg-sys-v{current}"
    base = before if main_push else git("merge-base", "HEAD", "origin/main")
    existing = git("tag", "--list", tag)
    if existing or current == version(base):
        # Compare with the released tree too, so another merge cannot silently
        # reuse a version that was taken while this branch was in flight.
        source = f"refs/tags/{tag}" if existing else base
        changed = git("diff", "--name-only", source, "HEAD", "--", *NATIVE_INPUTS)
        if changed:
            raise ValueError(f"Bump {MANIFEST} for native changes:\n{changed}")
        if not existing:
            raise ValueError(f"Missing {tag}. Retry the original release run.")
        return "reuse", tag

    return ("publish" if main_push or manual else "test"), tag


if __name__ == "__main__":
    mode, tag = plan(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"],
                     os.environ["BEFORE"], os.environ["PUBLISH_PRERELEASE"] == "true")
    print(f"{mode}: {tag}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"mode={mode}", f"tag={tag}", f"matrix={json.dumps(MATRIX)}", sep="\n", file=output)
