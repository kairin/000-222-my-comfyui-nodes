"""CLI entry: comfygo workflow (diagnose, apply, checkpoint)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .native_record import (
    check_record,
    compare_builtins,
    fetch_object_info,
    load_record,
    render_documents,
)
from .workflow_apply import (
    apply_result_exit_code,
    apply_workflow_file,
    list_checkpoints,
    restore_checkpoint_to_file,
)
from .workflow_diagnose import (
    DEFAULT_HOST,
    DiagnoseOptions,
    UrllibComfyClient,
    diagnose,
    report_exit_code,
    validate_workflow,
)
from .workflow_migrate import migrate_workflow_file


def _add_diagnose_parser(sub: argparse._SubParsersAction) -> None:
    diag = sub.add_parser(
        "diagnose",
        help="Validate workflow and emit structured JSON report",
    )
    source = diag.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--workflow", type=pathlib.Path, help="API-format workflow JSON file"
    )
    source.add_argument(
        "--prompt-id", type=str, help="Load workflow from ComfyUI history"
    )
    source.add_argument(
        "--latest-error",
        action="store_true",
        help="Diagnose the most recent error in ComfyUI history",
    )
    diag.add_argument("--host", type=str, default=DEFAULT_HOST, help="ComfyUI base URL")
    diag.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )


def _add_apply_parser(sub: argparse._SubParsersAction) -> None:
    apply_p = sub.add_parser("apply", help="Apply JSON patches to a workflow file")
    apply_p.add_argument(
        "--workflow", type=pathlib.Path, required=True, help="Input workflow JSON"
    )
    apply_p.add_argument(
        "--patch", type=pathlib.Path, required=True, help="Patch list JSON"
    )
    apply_p.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output path (default: <stem>.applied.json)",
    )
    apply_p.add_argument(
        "--validate",
        action="store_true",
        help="Validate patched workflow against live ComfyUI",
    )
    apply_p.add_argument(
        "--host", type=str, default=DEFAULT_HOST, help="ComfyUI base URL"
    )
    apply_p.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )


def _add_checkpoint_parser(sub: argparse._SubParsersAction) -> None:
    ckpt = sub.add_parser("checkpoint", help="List or restore workflow checkpoints")
    ckpt_sub = ckpt.add_subparsers(dest="checkpoint_command", required=True)
    ckpt_sub.add_parser("list", help="List saved checkpoints")
    restore_p = ckpt_sub.add_parser("restore", help="Restore checkpoint to a file")
    restore_p.add_argument("--id", type=str, required=True, help="Checkpoint id")
    restore_p.add_argument(
        "--output", type=pathlib.Path, required=True, help="Output workflow JSON path"
    )
    restore_p.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )


DEFAULT_RECORD_PATH = pathlib.Path("docs/native-migration-record.json")


def _default_repo_root() -> pathlib.Path:
    cwd = pathlib.Path.cwd()
    if (cwd / "docs" / "native-metadata.md").is_file():
        return cwd
    return pathlib.Path(__file__).resolve().parents[2]


def _add_record_parser(sub: argparse._SubParsersAction) -> None:
    rec = sub.add_parser(
        "record",
        help="Validate, render, or compare the native node migration record",
    )
    rec_sub = rec.add_subparsers(dest="record_command", required=True)

    check_p = rec_sub.add_parser("check", help="Validate migration record JSON")
    check_p.add_argument(
        "--record",
        type=pathlib.Path,
        default=DEFAULT_RECORD_PATH,
        help="Migration record JSON path",
    )
    check_p.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )

    render_p = rec_sub.add_parser(
        "render", help="Render record tables between markdown markers"
    )
    render_p.add_argument(
        "--record",
        type=pathlib.Path,
        default=DEFAULT_RECORD_PATH,
        help="Migration record JSON path",
    )
    render_p.add_argument(
        "--check",
        action="store_true",
        help="Check whether documents are up to date without writing",
    )
    render_p.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root containing docs/",
    )
    render_p.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )

    builtins_p = rec_sub.add_parser(
        "builtins", help="Compare recorded built-in nodes against /object_info"
    )
    builtins_p.add_argument("--host", type=str, required=True, help="ComfyUI base URL")
    builtins_p.add_argument(
        "--record",
        type=pathlib.Path,
        default=DEFAULT_RECORD_PATH,
        help="Migration record JSON path",
    )
    builtins_p.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )


def _add_migrate_parser(sub: argparse._SubParsersAction) -> None:
    mig = sub.add_parser(
        "migrate",
        help="Apply a verified native replacement to an editor workflow copy",
    )
    mig.add_argument(
        "--workflow",
        type=pathlib.Path,
        required=True,
        help="Input editor-format workflow JSON copy",
    )
    mig.add_argument(
        "--replace",
        "--class",
        dest="replace",
        type=str,
        required=True,
        help="Node class name to replace",
    )
    mig.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output workflow path (default: <stem>.migrated.json)",
    )
    mig.add_argument(
        "--host",
        type=str,
        default=None,
        help="Optional ComfyUI base URL for GET /object_info check",
    )
    mig.add_argument(
        "--dry-run",
        action="store_true",
        help="Run migration and checks without writing files",
    )
    mig.add_argument(
        "--record",
        type=pathlib.Path,
        default=DEFAULT_RECORD_PATH,
        help="Migration record JSON path",
    )
    mig.add_argument(
        "--pretty", action="store_true", help="Pretty-print JSON to stdout"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="comfygo workflow",
        description="Diagnose and patch ComfyUI API workflows for agent review.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_diagnose_parser(sub)
    _add_apply_parser(sub)
    _add_checkpoint_parser(sub)
    _add_record_parser(sub)
    _add_migrate_parser(sub)
    return parser


def _emit_json(data: dict, pretty: bool) -> None:
    if pretty:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(data, ensure_ascii=False))


def _cmd_diagnose(args: argparse.Namespace) -> int:
    options = DiagnoseOptions(
        host=args.host,
        workflow_path=args.workflow,
        prompt_id=args.prompt_id,
        latest_error=args.latest_error,
    )
    try:
        client = UrllibComfyClient(host=options.host)
        report = diagnose(client, options)
    except (ConnectionError, LookupError, ValueError) as exc:
        print(f"workflow diagnose: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"workflow diagnose: {exc}", file=sys.stderr)
        return 2

    _emit_json(report, args.pretty)
    return report_exit_code(report)


def _cmd_apply(args: argparse.Namespace) -> int:
    try:
        result = apply_workflow_file(
            args.workflow,
            args.patch,
            output_path=args.output,
        )
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"workflow apply: {exc}", file=sys.stderr)
        return 2

    workflow = result.pop("workflow")
    if args.validate:
        try:
            client = UrllibComfyClient(host=args.host)
            validation = validate_workflow(client, workflow)
            result["validation"] = validation
        except ConnectionError as exc:
            print(f"workflow apply: validate failed: {exc}", file=sys.stderr)
            return 2

    _emit_json(result, args.pretty)
    return apply_result_exit_code(result)


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    if args.checkpoint_command == "list":
        items = list_checkpoints()
        _emit_json({"checkpoints": items}, getattr(args, "pretty", False))
        return 0

    if args.checkpoint_command == "restore":
        try:
            restore_checkpoint_to_file(args.id, args.output)
        except (LookupError, ValueError, OSError) as exc:
            print(f"workflow checkpoint: {exc}", file=sys.stderr)
            return 2
        _emit_json(
            {
                "restored": True,
                "checkpoint_id": args.id,
                "output": str(args.output.resolve()),
            },
            args.pretty,
        )
        return 0

    print(
        f"workflow checkpoint: unknown command: {args.checkpoint_command}",
        file=sys.stderr,
    )
    return 2


def _cmd_record(args: argparse.Namespace) -> int:
    if args.record_command == "check":
        try:
            record = load_record(args.record)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"workflow record check: {exc}", file=sys.stderr)
            return 2
        errors = check_record(record)
        if errors:
            _emit_json({"ok": False, "errors": errors}, args.pretty)
            return 1
        _emit_json({"ok": True, "errors": []}, args.pretty)
        return 0

    if args.record_command == "render":
        try:
            record = load_record(args.record)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"workflow record render: {exc}", file=sys.stderr)
            return 2
        errors = check_record(record)
        if errors:
            _emit_json({"ok": False, "errors": errors}, args.pretty)
            return 1
        repo_root = (
            args.repo_root if args.repo_root is not None else _default_repo_root()
        )
        try:
            changed = render_documents(record, repo_root, check=args.check)
        except (ValueError, RuntimeError, OSError) as exc:
            _emit_json({"ok": False, "error": str(exc)}, args.pretty)
            print(f"workflow record render: {exc}", file=sys.stderr)
            return 1
        _emit_json(
            {
                "ok": True,
                "check": bool(args.check),
                "changed": [str(p) for p in changed],
            },
            args.pretty,
        )
        return 0

    if args.record_command == "builtins":
        try:
            record = load_record(args.record)
            object_info = fetch_object_info(args.host)
        except (
            OSError,
            json.JSONDecodeError,
            ValueError,
            ConnectionError,
            RuntimeError,
        ) as exc:
            print(f"workflow record builtins: {exc}", file=sys.stderr)
            return 2
        report = compare_builtins(record, object_info)
        _emit_json(report, args.pretty)
        return 0 if report["ok"] else 1

    print(
        f"workflow record: unknown command: {args.record_command}",
        file=sys.stderr,
    )
    return 2


def _cmd_migrate(args: argparse.Namespace) -> int:
    try:
        exit_code, report = migrate_workflow_file(
            args.workflow,
            args.replace,
            output_path=args.output,
            host=args.host,
            dry_run=args.dry_run,
            record_path=args.record,
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        print(f"workflow migrate: {exc}", file=sys.stderr)
        return 2

    _emit_json(report, args.pretty)
    if exit_code == 2:
        for err in report.get("check", {}).get("errors", []):
            print(f"workflow migrate: {err}", file=sys.stderr)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "diagnose":
        return _cmd_diagnose(args)
    if args.command == "apply":
        return _cmd_apply(args)
    if args.command == "checkpoint":
        return _cmd_checkpoint(args)
    if args.command == "record":
        return _cmd_record(args)
    if args.command == "migrate":
        return _cmd_migrate(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
