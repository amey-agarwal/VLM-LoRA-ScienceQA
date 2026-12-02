"""The starter files exist, and no submitted .py file uses a banned library (checked by reading the code)."""

import ast

import pytest
from conftest import SUBMISSION_DIR

BANNED_MODULES = {"peft", "trl", "unsloth", "lightning", "pytorch_lightning", "deepspeed"}
BANNED_TRANSFORMERS_NAMES = {"Trainer", "SFTTrainer", "TrainingArguments", "Seq2SeqTrainer",
                             "Seq2SeqTrainingArguments"}
SKIP_DIRS = {"public_tests", "hidden_tests", "__pycache__", ".git", ".venv", "venv"}


def banned_uses(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in BANNED_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in BANNED_MODULES:
                found.append(node.module)
            elif top == "transformers":
                found += [f"transformers.{a.name}" for a in node.names if a.name in BANNED_TRANSFORMERS_NAMES]
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_TRANSFORMERS_NAMES:
            if isinstance(node.value, ast.Name) and node.value.id == "transformers":
                found.append(f"transformers.{node.attr}")
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            arg = node.args[0].value
            if name in ("__import__", "import_module") and isinstance(arg, str) and arg.split(".")[0] in BANNED_MODULES:
                found.append(arg)
    return found


def python_files():
    return sorted(p for p in SUBMISSION_DIR.rglob("*.py") if not SKIP_DIRS & set(p.relative_to(SUBMISSION_DIR).parts))


@pytest.mark.parametrize("filename", ["lora.py", "vlm.py"])
def test_required_file_exists(filename):
    assert (SUBMISSION_DIR / filename).is_file(), f"missing {filename} in {SUBMISSION_DIR}"


def test_no_banned_libraries():
    problems = {}
    for path in python_files():
        found = banned_uses(path.read_text())
        if found:
            problems[str(path.relative_to(SUBMISSION_DIR))] = found
    assert not problems, f"banned libraries/classes: {problems}"
