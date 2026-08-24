from __future__ import annotations

import re
import sys
from pathlib import Path


_VAL_F1_PATTERN = re.compile(r"\bval_f1=([-+]?(?:\d+(?:\.\d*)?|\.\d+))")
_RUN_CONTEXT: dict[str, str] = {}
_BEST_F1 = float("-inf")


def _argument_value(flag: str) -> str | None:
    try:
        index = sys.argv.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(sys.argv):
        return None
    return sys.argv[index + 1]


def _run_progress(output_dir: Path) -> str:
    """Return the current completed-run position for full standalone profiles."""

    parent = output_dir.resolve().parent
    totals = {"core": 1170, "progressive": 450, "ablation": 375}
    total = totals.get(parent.name.lower())
    try:
        completed = sum(1 for _ in parent.rglob("result.json"))
    except OSError:
        return "?"
    if total is None:
        return str(completed + 1)
    return f"{completed + 1}/{total}"


def _capture_run_context(message: str) -> None:
    global _BEST_F1

    if not message.startswith("dataset=") or " | model=" not in message:
        return
    fields: dict[str, str] = {}
    for item in message.split(" | "):
        key, separator, value = item.partition("=")
        if separator:
            fields[key.strip()] = value.strip()

    output_value = _argument_value("--output-dir")
    output_dir = Path(output_value) if output_value else None
    dataset = output_dir.name if output_dir else fields.get("dataset", "?")
    fold = fields.get("fold", "?").split(" ", 1)[0]
    _RUN_CONTEXT.clear()
    _RUN_CONTEXT.update(
        {
            "dataset": dataset,
            "model": fields.get("model", "?"),
            "seed": fields.get("training_seed", "?"),
            "fold": fold,
            "run": _run_progress(output_dir) if output_dir else "?",
        }
    )
    _BEST_F1 = float("-inf")


def _format_epoch_message(message: str) -> str:
    global _BEST_F1

    if not message.startswith("epoch="):
        return message
    match = _VAL_F1_PATTERN.search(message)
    if match is None:
        return message
    current_f1 = float(match.group(1))
    _BEST_F1 = max(_BEST_F1, current_f1)
    best_text = f"best_f1={_BEST_F1:.4f}"
    message = message[: match.end()] + f" {best_text}" + message[match.end() :]
    if not _RUN_CONTEXT:
        return message
    epoch, separator, remainder = message.partition(" ")
    context = " ".join(
        f"{key}={_RUN_CONTEXT[key]}" for key in ("dataset", "model", "seed", "fold", "run")
    )
    return f"{epoch} {context}{separator}{remainder}"


def console_line(message: object = "", *, leading_blank: bool = False) -> None:
    """Write one live-console line without relying on terminal LF translation."""

    text = str(message)
    _capture_run_context(text)
    text = _format_epoch_message(text)
    newline = "\n" if sys.stdout.isatty() else "\r\n"
    prefix = newline if leading_blank else ""
    sys.stdout.write(f"{prefix}{text}{newline}")
    sys.stdout.flush()
