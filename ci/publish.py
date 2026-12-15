"""Publish a verified package once. Only the release job receives a write token."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def api(endpoint, *, method="GET", data=None, upload=None, paginate=False):
    args = ["gh", "api", "--method", method, endpoint]
    if paginate:
        args += ["--paginate", "--slurp"]
    if data is not None:
        args += ["--input", "-"]
    if upload is not None:
        args += ["-H", "Content-Type: application/octet-stream", "--input", str(upload)]
    return json.loads(subprocess.check_output(args, input=json.dumps(data) if data else None, text=True))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assets(directory, manifest_digest):
    manifest = directory / "SHA256SUMS"
    if sha256(manifest) != manifest_digest:
        raise ValueError("The release manifest differs from the verified package")
    expected = {"SHA256SUMS": "sha256:" + manifest_digest}
    for path in directory.iterdir():
        if path.name == "SHA256SUMS":
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.(rs|zip)", path.name) or path.is_symlink():
            raise ValueError(f"Unexpected asset: {path}")
        expected[path.name] = "sha256:" + sha256(path)
    lines = [f"{value[7:]}  {name}" for name, value in expected.items() if name != "SHA256SUMS"]
    if not lines or sorted(lines) != sorted(manifest.read_text().splitlines()):
        raise ValueError("Release files differ from SHA256SUMS")
    return expected


def publish(repo, tag, sha, directory, manifest_digest):
    prerelease = "-" in tag.removeprefix("effempeg-sys-v")
    expected = assets(directory, manifest_digest)
    prefix = f"repos/{repo}"
    releases = f"{prefix}/releases"
    pages = api(f"{releases}?per_page=100", paginate=True)
    matches = [r for page in pages for r in page if r["tag_name"] == tag]
    if len(matches) > 1:
        raise ValueError(f"Multiple releases for {tag}")

    def check_tag():
        refs = api(f"{prefix}/git/matching-refs/tags/{tag}")
        for ref in refs:
            if ref["ref"] == f"refs/tags/{tag}":
                if ref["object"]["sha"] != sha:
                    raise ValueError(f"Tag {tag} already points to another commit")
                return True
        return False

    def uploaded(release):
        return {a["name"]: a["digest"] for a in release["assets"] if a["state"] == "uploaded"}

    tagged = check_tag()
    if matches:
        release = matches[0]
        if not release["draft"]:
            if not tagged or uploaded(release) != expected:
                raise ValueError(f"Conflicting published release for {tag}")
            print(f"{tag} already published")
            return
        if release["target_commitish"] != sha or release["prerelease"] != prerelease:
            raise ValueError(f"Conflicting draft for {tag}")
    else:
        if tagged:
            raise ValueError(f"Refusing to reuse an existing tag: {tag}")
        release = api(releases, method="POST", data={
            "tag_name": tag, "name": tag, "target_commitish": sha,
            "draft": True, "prerelease": prerelease,
        })

    # Failed-job retries can resume the same draft. Never replace or delete an asset.
    existing = uploaded(release)
    if len(existing) != len(release["assets"]) or existing.items() - expected.items():
        raise ValueError(f"Check the incomplete or conflicting assets in the {tag} draft")
    endpoint = f"{releases}/{release['id']}"
    for name in sorted(expected.keys() - existing.keys()):
        api(f"https://uploads.github.com/{endpoint}/assets?name={name}",
            method="POST", upload=directory / name)

    draft = api(endpoint)
    if (not draft["draft"] or draft["tag_name"] != tag or draft["target_commitish"] != sha
            or draft["prerelease"] != prerelease or len(draft["assets"]) != len(expected)
            or uploaded(draft) != expected):
        raise ValueError(f"Draft verification failed for {tag}")
    check_tag()
    result = api(endpoint, method="PATCH", data={"draft": False, "make_latest": "false"})
    if result["draft"] or not check_tag():
        raise ValueError(f"Could not verify published {tag}")
    print(result["html_url"])


if __name__ == "__main__":
    tag = os.environ["TAG"]
    if not re.fullmatch(r"effempeg-sys-v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", tag):
        raise ValueError(f"Invalid tag: {tag}")
    if os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        if "-" not in tag.removeprefix("effempeg-sys-v") or os.environ["PUBLISH_PRERELEASE"] != "true":
            raise ValueError("Manual publishing requires an explicit prerelease request")
    elif os.environ["GITHUB_EVENT_NAME"] != "push" or os.environ["GITHUB_REF"] != "refs/heads/main":
        raise ValueError("Automatic publishing only runs on main")
    publish(os.environ["GITHUB_REPOSITORY"], tag, os.environ["GITHUB_SHA"],
            Path("release"), os.environ["MANIFEST_DIGEST"])
