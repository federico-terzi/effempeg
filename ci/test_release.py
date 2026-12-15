"""Release safety checks. These tests never contact GitHub."""

from contextlib import chdir
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ci.package import assemble, sha256
from ci.plan import MANIFEST, plan
from ci.publish import publish


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.git("init", "-q", "-b", "main")
        Path(MANIFEST).parent.mkdir()
        self.commit("6.1.1")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("tag", "effempeg-sys-v6.1.1")

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.org",
                        *args], check=True)

    def commit(self, version):
        Path(MANIFEST).write_text(f'[package]\nversion = "{version}"\n')
        self.git("add", ".")
        self.git("commit", "-qm", "test")

    def test_release_on_main_only(self):
        self.commit("6.1.2")
        self.assertEqual(plan("push", "refs/heads/fix", "", False)[0], "test")
        self.assertEqual(plan("push", "refs/heads/main", "HEAD^", False),
                         ("publish", "effempeg-sys-v6.1.2"))
        self.git("tag", "effempeg-sys-v6.1.2")
        self.assertEqual(plan("push", "refs/heads/main", "HEAD^", False)[0], "reuse")

    def test_wrapper_reuses_binaries_but_native_changes_require_bump(self):
        Path("wrapper.rs").touch()
        self.commit("6.1.1")
        self.assertEqual(plan("push", "refs/heads/main", "HEAD^", False)[0], "reuse")
        Path("configure.py").touch()
        self.commit("6.1.1")
        with self.assertRaisesRegex(ValueError, "Bump"):
            plan("push", "refs/heads/main", "HEAD^", False)

    def test_manual_requires_opt_in_and_prerelease_version(self):
        event, branch = "workflow_dispatch", "refs/heads/preview"
        with self.assertRaisesRegex(ValueError, "prerelease"):
            plan(event, branch, "", True)
        self.commit("6.1.2-rc.1")
        self.assertEqual(plan(event, branch, "", False)[0], "test")
        self.assertEqual(plan(event, branch, "", True), ("publish", "effempeg-sys-v6.1.2-rc.1"))


class PackageTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.artifacts = root / "artifacts"
        self.output = root / "release"
        self.matrix = {"configuration": ["standard", "other"], "platform": [{"target": "mac"}]}
        for config in self.matrix["configuration"]:
            folder = self.artifacts / f"{config}-mac"
            folder.mkdir(parents=True)
            with (folder / "SHA256SUMS").open("w") as sums:
                for kind in ("bindings", "includes", "sharedlibs"):
                    ext = "rs" if kind == "bindings" else "zip"
                    path = folder / f"{config}_{kind}_mac.{ext}"
                    path.write_bytes(b"test")
                    print(f"{sha256(path)}  {path.name}", file=sums)

    def test_incomplete_or_corrupt_matrix(self):
        path = self.artifacts / "other-mac/other_includes_mac.zip"
        path.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            assemble(self.artifacts, self.output, self.matrix)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            assemble(self.artifacts, self.output, self.matrix)
        self.assertFalse(self.output.exists())

    def test_bad_upload_leaves_the_stable_release_in_draft(self):
        assemble(self.artifacts, self.output, self.matrix)
        tag = "effempeg-sys-v6.1.2"
        draft = {}

        def github(endpoint, *, method="GET", data=None, upload=None, paginate=False):
            self.assertNotEqual(method, "PATCH")
            if paginate or "matching-refs" in endpoint:
                return []
            if data:
                draft.update(data, id=1, assets=[])
            if upload:
                draft["assets"].append(dict(name=upload.name, digest="corrupt", state="uploaded"))
            return draft

        with patch("ci.publish.api", side_effect=github):
            with self.assertRaisesRegex(ValueError, "Draft verification"):
                publish("owner/repo", tag, "abc", self.output, sha256(self.output / "SHA256SUMS"))
        self.assertTrue(draft["draft"])
        self.assertFalse(draft["prerelease"])
        self.assertEqual(draft["target_commitish"], "abc")

    def test_publish_resumes_draft_checks_digests_and_never_replaces(self):
        assemble(self.artifacts, self.output, self.matrix)
        tag = "effempeg-sys-v6.1.2-rc.1"
        manifest = self.output / "SHA256SUMS"
        args = ("owner/repo", tag, "abc", self.output, sha256(manifest))
        drafts, refs, writes = [], [], []

        def github(endpoint, *, method="GET", data=None, upload=None, paginate=False):
            if paginate:
                return [drafts]
            if "matching-refs" in endpoint:
                return refs
            if method == "GET":
                return drafts[0]
            writes.append(method)
            if upload:
                drafts[0]["assets"].append(dict(name=upload.name, digest="sha256:" + sha256(upload),
                                                state="uploaded"))
            elif method == "POST":
                drafts.append(dict(data, assets=[], id=1, html_url="test"))
            else:
                self.assertEqual(method, "PATCH")
                self.assertEqual(len(drafts[0]["assets"]), 7)
                drafts[0].update(data)
                refs.append({"ref": f"refs/tags/{tag}", "object": {"sha": "abc"}})
            return drafts[0]

        with patch("ci.publish.api", side_effect=github):
            publish(*args)
            self.assertTrue(drafts[0]["prerelease"])
            self.assertFalse(drafts[0]["draft"])
            writes.clear()
            publish(*args)
            self.assertEqual(writes, [])
            refs[0]["object"]["sha"] = "different"
            with self.assertRaisesRegex(ValueError, "another commit"):
                publish(*args)
            self.assertEqual(writes, [])

            refs.clear()
            drafts[0]["draft"] = True
            asset = drafts[0]["assets"].pop()
            drafts[0]["assets"].append(dict(asset, digest="wrong"))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                publish(*args)
            self.assertEqual(writes, [])
            drafts[0]["assets"].pop()
            publish(*args)
            self.assertEqual(writes, ["POST", "PATCH"])
