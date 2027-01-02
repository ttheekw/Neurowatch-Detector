"""Checks of the release workflow. Only the signature check's shell script is
run, with a stand-in cargo; nothing else is."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
RELEASE = (WORKFLOWS / "release.yml").read_text()
NEUROWATCH_CHECKOUT = "Check out NeuroWatch for its release verifier"
VERIFY = "Check the signed SHA256SUMS with NeuroWatch's verifier"
UPLOAD = "Create the release and upload the packages"


def job(name):
    """The text of one job: from its key to the next job's (or the end)."""
    start = RELEASE.index(f"\n  {name}:\n")
    following = re.search(r"\n  [\w-]+:\n", RELEASE[start + 1:])
    return RELEASE[start:start + 1 + following.start()] if following else RELEASE[start:]


def step(job_text, name):
    """The text of one named step of a job: up to the next step (or the job's end)."""
    start = job_text.index(f"\n      - name: {name}\n")
    following = job_text.find("\n      - ", start + 1)
    return job_text[start:following] if following != -1 else job_text[start:]


def run_script(step_text):
    """A step's `run: |` block, unindented."""
    lines = step_text.split("\n")
    body = []
    for line in lines[lines.index("        run: |") + 1:]:
        if line.strip() and not line.startswith(" " * 10):
            break
        body.append(line[10:])
    return "\n".join(body).strip() + "\n"


class ReleaseWorkflowTests(unittest.TestCase):
    def test_a_manual_run_builds_every_package_and_publishes_nothing(self):
        triggers = RELEASE[RELEASE.index("\non:\n"):RELEASE.index("\npermissions:\n")]
        self.assertIn("workflow_dispatch:", triggers)
        self.assertIn("tags:\n      - 'v*'", triggers)
        # Only a pushed version tag publishes; a manual run started from a tag does not.
        self.assertIn("if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
                      job("publish"))
        for name in ("package-linux", "package-windows", "install-linux"):
            self.assertNotIn("\n    if:", job(name), name)

    def test_the_image_is_checked_before_it_is_uploaded(self):
        docker = job("docker")
        order = [docker.index(f"- name: {name}") for name in (
            "Build the image", "Check what is in the image", "Start it as users do",
            "Push the image for this architecture")]
        self.assertEqual(order, sorted(order))
        self.assertIn("startsWith(github.ref, 'refs/tags/v')",
                      step(docker, "Push the image for this architecture"))
        # The build sees the Dockerfile and the package, never the checkout.
        build = step(docker, "Build the image")
        self.assertEqual(build.count("cp "), 2)
        self.assertIn('"$context"\n', build)
        # The release waits for the check; the public tags wait for the release.
        self.assertIn("install-linux, docker]", job("publish"))
        self.assertIn("needs: [version, docker, publish]", job("publish-docker"))
        dockerfile = (WORKFLOWS.parents[1] / "docker/Dockerfile").read_text()
        self.assertNotRegex(dockerfile, r"(?m)^(COPY|ADD) ")
        self.assertRegex(dockerfile, r"(?m)^FROM ubuntu:24\.04@sha256:[0-9a-f]{64}$")
        self.assertRegex(dockerfile, r"(?m)^USER 1000:1000$")

    def test_only_the_publishing_job_may_write_or_sign(self):
        self.assertIn("\npermissions:\n  contents: read\n", RELEASE)
        for name in ("version", "package-linux", "package-windows", "install-linux"):
            self.assertNotIn("permissions:", job(name), name)
        self.assertIn("permissions:\n      contents: write\n", job("publish"))
        self.assertIn("id-token: write", job("publish"))

    def test_the_checksums_are_signed_before_they_are_uploaded(self):
        publish = job("publish")
        sums = publish.index("xargs sha256sum > SHA256SUMS")
        sign = publish.index("cosign sign-blob --yes --bundle SHA256SUMS.sigstore.json SHA256SUMS")
        upload = publish.index("gh release create")
        self.assertLess(sums, sign)
        self.assertLess(sign, upload)

    def test_the_signature_is_checked_with_the_pinned_neurowatchs_verifier_before_upload(self):
        publish = job("publish")
        sign = publish.index("cosign sign-blob --yes --bundle SHA256SUMS.sigstore.json SHA256SUMS")
        checkout = publish.index(f"- name: {NEUROWATCH_CHECKOUT}\n")
        verify = publish.index(f"- name: {VERIFY}\n")
        upload = publish.index(f"- name: {UPLOAD}\n")
        self.assertLess(sign, checkout)
        self.assertLess(checkout, verify)
        self.assertLess(verify, upload)
        self.assertLess(verify, publish.index("gh release upload"))
        self.assertLess(verify, publish.index("gh release create"))

        # NeuroWatch at the commit in neurowatch.ref, the one the Linux
        # packages' GStreamer comes from.
        self.assertIn("ref=$(tr -d '[:space:]' < neurowatch.ref)", job("version"))
        nw = step(publish, NEUROWATCH_CHECKOUT)
        self.assertIn("uses: actions/checkout@", nw)
        self.assertIn("repository: ttheekw/Neurowatch\n", nw)
        self.assertIn("ref: ${{ needs.version.outputs.neurowatch-ref }}\n", nw)
        self.assertIn("path: Neurowatch\n", nw)
        # The job's token can write releases; it must not be left in the checkout.
        self.assertIn("persist-credentials: false", nw)

        check = step(publish, VERIFY)
        self.assertIn("working-directory: Neurowatch\n", check)
        self.assertIn("RELEASE_TAG: ${{ needs.version.outputs.tag }}\n", check)
        self.assertNotIn("GH_TOKEN", check)
        self.assertNotIn("secrets.", check)
        script = run_script(check)
        # Values come in through env, never pasted into the script.
        self.assertNotIn("${{", script)
        self.assertLess(script.index("if [[ ! -f crates/nw-release-verify/Cargo.toml ]]"),
                        script.index("cargo run --locked -p nw-release-verify"))
        self.assertLess(script.index('if [[ ! "$RELEASE_TAG" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]'),
                        script.index("cargo run --locked -p nw-release-verify"))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_signature_check_is_skipped_until_the_pinned_neurowatch_has_the_verifier(self):
        script = run_script(step(job("publish"), VERIFY))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            calls = tmp / "cargo-calls"
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            cargo = bin_dir / "cargo"
            cargo.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CARGO_CALLS"\n')
            cargo.chmod(0o755)
            neurowatch = tmp / "Neurowatch"
            neurowatch.mkdir()
            env = dict(os.environ,
                       PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                       CARGO_CALLS=str(calls),
                       GITHUB_REPOSITORY="ttheekw/Neurowatch-Detector",
                       GITHUB_WORKSPACE=str(tmp),
                       RELEASE_TAG="v1.2.3",
                       NEUROWATCH_REF="0" * 40)

            def run():
                return subprocess.run(["bash", "-c", script], cwd=neurowatch, env=env,
                                      capture_output=True, text=True)

            skipped = run()
            self.assertEqual(skipped.returncode, 0, skipped.stderr)
            self.assertIn("::notice", skipped.stdout)
            self.assertIn("0" * 40, skipped.stdout)
            self.assertFalse(calls.exists(), "cargo ran without the verifier")

            crate = neurowatch / "crates/nw-release-verify"
            crate.mkdir(parents=True)
            (crate / "Cargo.toml").write_text("")
            checked = run()
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertNotIn("::notice", checked.stdout)
            self.assertEqual(calls.read_text().splitlines(), [
                "run", "--locked", "-p", "nw-release-verify", "--",
                "--repository", "ttheekw/Neurowatch-Detector", "--tag", "v1.2.3",
                f"{tmp}/dist/release/SHA256SUMS",
                f"{tmp}/dist/release/SHA256SUMS.sigstore.json",
            ])

            # A signature the verifier refuses fails the step, so nothing is published.
            cargo.write_text("#!/bin/sh\nexit 1\n")
            self.assertNotEqual(run().returncode, 0)

            # A pre-release is not checked (the verifier accepts only
            # vMAJOR.MINOR.PATCH; one-click setup installs only stable
            # releases) and is still published, even with the verifier present.
            calls.unlink()
            cargo.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CARGO_CALLS"\nexit 1\n')
            for tag in ("v1.2.3-rc.1", "v1.2.3-beta"):
                env["RELEASE_TAG"] = tag
                pre = run()
                self.assertEqual(pre.returncode, 0, pre.stderr)
                self.assertIn("::notice", pre.stdout)
                self.assertIn(f"{tag} is a pre-release", pre.stdout)
                self.assertIn("vMAJOR.MINOR.PATCH", pre.stdout)
                self.assertFalse(calls.exists(), f"cargo ran for pre-release {tag}")

            # Without the verifier too, a pre-release gets the pre-release notice.
            shutil.rmtree(neurowatch / "crates")
            pre = run()
            self.assertEqual(pre.returncode, 0, pre.stderr)
            self.assertIn("is a pre-release", pre.stdout)
            self.assertFalse(calls.exists(), "cargo ran for a pre-release")

    def test_the_clean_distributions_are_pulled_by_digest(self):
        install = job("install-linux")
        images = re.findall(r"^\s+- \{image: '([^']+)'(.*)\}$", install, re.MULTILINE)
        self.assertEqual(len(images), 10)
        digests = {}
        for image, rest in images:
            found = re.search(r"digest: '(sha256:[0-9a-f]{64})'", rest)
            self.assertIsNotNone(found, image)
            # One tag, one digest: the multi-architecture index both runners pull.
            self.assertEqual(digests.setdefault(image, found.group(1)), found.group(1), image)
        self.assertIn("IMAGE: ${{ matrix.image }}@${{ matrix.digest }}", install)

    def test_every_action_is_pinned_to_a_commit(self):
        # A tag or branch can be moved to other code, which would then run in
        # the jobs that build and publish the packages.
        for workflow in sorted(WORKFLOWS.glob("*.yml")):
            for line in workflow.read_text().splitlines():
                if "uses:" in line and "uses: ./" not in line:
                    self.assertRegex(line, r"uses: [\w.-]+/[\w./-]+@[0-9a-f]{40} # \S+$",
                                     f"{workflow.name}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
