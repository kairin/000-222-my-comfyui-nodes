"""Offline safety and schema tests for the Vision Lab #167 R3 resolver."""

import json
import subprocess

import pytest

from scripts import vision_lab_drive_resolver as resolver

IDS = {key: f"folder-{index}" for index, key in enumerate(resolver.FOLDER_KEYS)}


def _config(size=None):
    raw = json.dumps({"folders": IDS}, separators=(",", ":")).encode()
    return raw if size is None else raw[:size]


def fake_rclone(monkeypatch, *, listing=None, raw=None, stats=None, commands=None):
    if listing is None:
        listing = [{"Name": "vision-lab.json", "IsDir": False, "Size": len(raw)}]
    if stats is None:
        stats = {value: {"ID": value, "IsDir": True} for value in IDS.values()}
    commands = commands if commands is not None else []

    def run(argv, **kwargs):
        commands.append(list(argv))
        assert argv[0] == "rclone"
        if argv[1] == "lsjson" and "--stat" not in argv:
            return subprocess.CompletedProcess(
                argv, 0, json.dumps(listing).encode(), b""
            )
        if argv[1] == "cat":
            return subprocess.CompletedProcess(argv, 0, raw, b"")
        ident = argv[argv.index("--drive-root-folder-id") + 1]
        payload = stats.get(ident, {})
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload).encode(), b"")

    monkeypatch.setattr(resolver.subprocess, "run", run)
    return commands


def test_resolves_schema_and_stats_each_stable_id(monkeypatch):
    raw = _config()
    commands = fake_rclone(monkeypatch, raw=raw)
    assert resolver.resolve("private_alias", "parent-id", "vision-lab.json") == IDS
    assert sum(cmd[1] == "lsjson" and "--stat" in cmd for cmd in commands) == 7
    assert all("--drive-root-folder-id" in cmd for cmd in commands)
    listing = next(
        cmd for cmd in commands if cmd[1] == "lsjson" and "--stat" not in cmd
    )
    assert listing[listing.index("--include") + 1] == "/vision-lab.json"
    assert "--files-only" in listing
    cat = next(cmd for cmd in commands if cmd[1] == "cat")
    assert cat[cat.index("--count") + 1] == str(len(raw) + 1)
    assert {cmd[1] for cmd in commands} <= {"lsjson", "cat"}


@pytest.mark.parametrize("alias", ["", "https://example", "alias:path", "alias extra"])
def test_rejects_non_alias_locators_before_subprocess(monkeypatch, alias):
    monkeypatch.setattr(
        resolver.subprocess, "run", lambda *_a, **_k: pytest.fail("I/O")
    )
    with pytest.raises(resolver.ResolutionError, match="remote alias"):
        resolver.resolve(alias, "parent-id", "vision-lab.json")


@pytest.mark.parametrize(
    "document",
    [
        {"folders": {"logs": "only"}},
        {"folders": {**IDS, "extra": "x"}},
        {"folders": {**IDS, "logs": IDS["models"]}},
    ],
)
def test_rejects_schema_or_duplicate_ids_before_folder_stats(monkeypatch, document):
    raw = json.dumps(document).encode()
    commands = fake_rclone(monkeypatch, raw=raw)
    with pytest.raises(resolver.ResolutionError):
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert not any("--stat" in cmd for cmd in commands)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"folders":'
        + json.dumps(IDS).encode()
        + b',"folders":'
        + json.dumps(IDS).encode()
        + b"}",
        b'{"folders":{"logs":"a","logs":"b"}}',
        b"\xff\xfe",
        b"{not-json",
    ],
)
def test_duplicate_keys_and_malformed_config_fail_closed(monkeypatch, raw):
    commands = fake_rclone(monkeypatch, raw=raw)
    with pytest.raises(resolver.ResolutionError):
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert not any("--stat" in cmd for cmd in commands)


@pytest.mark.parametrize(
    "listing",
    [
        [],
        [
            {"Name": "vision-lab.json", "IsDir": False, "Size": 2},
            {"Name": "vision-lab.json", "IsDir": False, "Size": 2},
        ],
    ],
)
def test_missing_or_duplicate_config_stops_before_cat(monkeypatch, listing):
    commands = fake_rclone(monkeypatch, listing=listing, raw=b"{}")
    with pytest.raises(resolver.ResolutionError):
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert not any(cmd[1] == "cat" for cmd in commands)


def test_rejects_size_mismatch_and_bounds_config(monkeypatch):
    raw = _config()
    commands = fake_rclone(
        monkeypatch,
        raw=raw,
        listing=[{"Name": "vision-lab.json", "IsDir": False, "Size": len(raw) + 1}],
    )
    with pytest.raises(resolver.ResolutionError):
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert any(cmd[1] == "cat" for cmd in commands)


@pytest.mark.parametrize(
    "stat", [{"ID": "wrong", "IsDir": True}, {"ID": "folder-0", "IsDir": False}, {}]
)
def test_folder_id_and_directory_mismatch_blocks(monkeypatch, stat):
    raw = _config()
    stats = {value: {"ID": value, "IsDir": True} for value in IDS.values()}
    stats[IDS["logs"]] = stat
    fake_rclone(monkeypatch, raw=raw, stats=stats)
    with pytest.raises(resolver.ResolutionError):
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")


def test_folder_failure_names_role_but_not_private_id(monkeypatch):
    raw = _config()
    stats = {value: {"ID": value, "IsDir": True} for value in IDS.values()}
    stats[IDS["logs"]] = {"ID": "wrong", "IsDir": False}
    fake_rclone(monkeypatch, raw=raw, stats=stats)
    with pytest.raises(resolver.ResolutionError, match="logs") as exc:
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert IDS["logs"] not in str(exc.value) and "wrong" not in str(exc.value)


def test_inaccessible_folder_is_role_specific_and_redacted(monkeypatch):
    raw = _config()
    commands = fake_rclone(monkeypatch, raw=raw)
    original = resolver.subprocess.run

    def deny_stat(argv, **kwargs):
        if argv[1] == "lsjson" and "--stat" in argv:
            return subprocess.CompletedProcess(argv, 1, b"", b"private provider detail")
        return original(argv, **kwargs)

    monkeypatch.setattr(resolver.subprocess, "run", deny_stat)
    with pytest.raises(resolver.ResolutionError, match="logs") as exc:
        resolver.resolve("private_alias", "parent-id", "vision-lab.json")
    assert "folder-0" not in str(exc.value)
    assert not any(cmd[1] not in {"lsjson", "cat"} for cmd in commands)


def test_moved_folder_survives_when_id_and_stat_remain_stable(monkeypatch):
    raw = _config()
    stats = {
        value: {"ID": value, "Name": "renamed-after-move", "IsDir": True}
        for value in IDS.values()
    }
    fake_rclone(monkeypatch, raw=raw, stats=stats)
    assert resolver.resolve("private_alias", "parent-id", "vision-lab.json") == IDS


def test_dry_run_plan_redacts_ids_and_has_no_writes_or_tree_inventory():
    plan = resolver._plan(IDS)
    text = json.dumps(plan)
    assert plan["writes"] == 0 and plan["folder_contents_listed"] == 0
    assert all(item["id"] != IDS[item["key"]] for item in plan["folders"])
    assert "folder-0" not in text


def test_cli_requires_dry_run():
    with pytest.raises(SystemExit):
        resolver.parse_args(
            [
                "--remote-alias",
                "a",
                "--config-parent-id",
                "p",
                "--config-name",
                "x.json",
            ]
        )
