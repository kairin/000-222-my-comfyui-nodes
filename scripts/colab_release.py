"""Select a published Colab release, then freeze every download to its commit."""

import json
import re
import subprocess
import urllib.request

PREVIEW_BRANCH = "20261231-054037-colab-pinned-bootstrap"
RELEASE_PATTERN = r"release-v-([0-9]+)\.([0-9]+)\.([0-9]+)"


class NoPublishedRelease(ValueError):
    """A successful check found no eligible publication."""


def published_tag(repo, selection):
    """Choose by numeric version, irrespective of the GitHub publication dates."""
    if selection != "release-v-*" and not re.fullmatch(RELEASE_PATTERN, selection):
        raise ValueError("Choose release-v-*, an exact release-v-X.Y.Z tag or preview.")
    versions = {}
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}"
        with urllib.request.urlopen(url, timeout=30) as response:
            releases = json.load(response)
        if not isinstance(releases, list):
            raise TypeError("Invalid GitHub releases response.")
        for item in releases:
            if item["draft"] or item["prerelease"] or not item.get("published_at"):
                continue
            tag = item["tag_name"]
            match = re.fullmatch(RELEASE_PATTERN, tag)
            if match and selection in ("release-v-*", tag):
                version = tuple(map(int, match.groups()))
                if versions.setdefault(version, tag) != tag:
                    raise ValueError(f"Ambiguous version {tag}. Select an exact tag.")
        if len(releases) < 100:
            break
        page += 1
    if not versions:
        raise NoPublishedRelease(
            f"No published stable release matches {selection}. "
            "For review only, select preview and run again."
        )
    return versions[max(versions)]


def resolve_release(repo, selection):
    """Resolve lightweight and annotated tags without following a moving branch."""
    if selection == "preview":
        name = PREVIEW_BRANCH
        ref = f"refs/heads/{name}"
    else:
        name = published_tag(repo, selection)
        ref = f"refs/tags/{name}"
    result = subprocess.check_output(
        [
            "git",
            "ls-remote",
            "--exit-code",
            f"https://github.com/{repo}.git",
            ref,
            ref + "^{}",
        ],
        stderr=subprocess.DEVNULL,
        timeout=30,
        text=True,
    )
    refs = {key: sha for sha, key in (line.split() for line in result.splitlines())}
    commit = refs.get(ref + "^{}", refs.get(ref, ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Cannot resolve {name} to a Git commit.")
    return name, commit
