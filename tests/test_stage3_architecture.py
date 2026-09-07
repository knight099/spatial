"""Stage 3 Task 11: the shape of `core/do/`, asserted rather than described.

Every claim the design makes about what this package cannot do is checked here by
reading the source: no path in a public signature, no shell, no `eval`, no blanket
except, no default signing secret, no callable in the undo journal. Prose drifts;
these fail.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.do.registry import SkillRegistry
from core.do.risk import RiskTier
from core.do.skills import register_builtin_skills
from core.do.tokens import Capability

# Absolute, so the assertions hold whatever directory pytest was started from.
REPO = Path(__file__).resolve().parent.parent
DO = REPO / "core" / "do"

# A path may cross this boundary in exactly two places, both of them wiring rather
# than a request: the objects the server constructs at startup, and the credential
# file reader. Anything else would give a request somewhere to put a path.
PATH_EXEMPT = {
    ("core/do/audit.py", "__init__"),
    ("core/do/brokers/files.py", "__init__"),
    ("core/do/credentials.py", "load_credentials"),
    ("core/do/credentials.py", "write_credential"),
}


def modules() -> list[Path]:
    found = sorted(path for path in DO.rglob("*.py") if "__pycache__" not in path.parts)
    assert len(found) >= 12
    return found


def parsed() -> list[tuple[Path, ast.Module]]:
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in modules()]


def test_core_do_imports_nothing_from_ai_providers_or_apps() -> None:
    """The gateway is domain logic. It cannot depend on a model or a route."""
    forbidden = ("ai", "providers", "apps", "devices", "transport")
    offences: list[str] = []
    for path, tree in parsed():
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in forbidden:
                    offences.append(f"{path}: {name}")
    assert offences == []


def test_no_public_function_in_core_do_accepts_a_path() -> None:
    offences: list[str] = []
    for path, tree in parsed():
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if node.name.startswith("_") and node.name != "__init__":
                continue
            if (str(path.relative_to(REPO)), node.name) in PATH_EXEMPT:
                continue
            arguments = [*node.args.args, *node.args.kwonlyargs, *node.args.posonlyargs]
            for argument in arguments:
                annotation = ast.unparse(argument.annotation) if argument.annotation else ""
                if "Path" in annotation:
                    offences.append(f"{path}:{node.lineno} {node.name}({argument.arg})")
    assert offences == []
    # And the exemption list is real: each entry names a function that still exists.
    for file_name, function_name in PATH_EXEMPT:
        source = (REPO / file_name).read_text(encoding="utf-8")
        assert f"def {function_name}(" in source, f"{file_name}:{function_name}"


def test_nothing_in_core_do_can_run_a_shell_or_evaluate_a_string() -> None:
    """One module may start a process, and only from a fixed argv list."""
    offences: list[str] = []
    for path, tree in parsed():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                rendered = ast.unparse(node.func)
                if rendered in {"eval", "exec", "compile", "__import__", "os.system"}:
                    offences.append(f"{path}:{node.lineno} {rendered}")
                starts_a_process = rendered.startswith(
                    ("subprocess.", "os.exec", "os.spawn", "pty.")
                )
                if starts_a_process and path != DO / "brokers" / "process.py":
                    offences.append(f"{path}:{node.lineno} {rendered}")
            if isinstance(node, ast.keyword) and node.arg == "shell":
                offences.append(f"{path}:{node.lineno} shell={ast.unparse(node.value)}")
    assert offences == [f"{DO / 'brokers' / 'process.py'}:71 shell=False"]
    # The one launch site passes a list built from a registered alias, never a string.
    launcher = (DO / "brokers" / "process.py").read_text(encoding="utf-8")
    assert "subprocess.Popen(list(found.argv), shell=False)" in launcher
    calls = [
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(launcher))
        if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("subprocess.")
    ]
    assert calls == ["subprocess.Popen"]  # exactly one launch site, not two
    assert "pickle" not in launcher


def test_no_blanket_except_hides_a_refusal() -> None:
    """`except Exception` around a handler would turn a bug into a plausible refusal.

    The gateway catches a named tuple of handler failures instead; see `_HANDLER_FAILURES`.
    """
    offences: list[str] = []
    for path, tree in parsed():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler) or node.type is None:
                continue
            if ast.unparse(node.type) in {"Exception", "BaseException"}:
                offences.append(f"{path}:{node.lineno}")
        if any(
            isinstance(node, ast.ExceptHandler) and node.type is None
            for node in ast.walk(tree)
        ):
            offences.append(f"{path}: bare except")
    assert offences == []


def test_there_is_no_default_token_secret_anywhere() -> None:
    from core.config import settings

    assert "do_token_secret" in type(settings).model_fields
    assert type(settings).model_fields["do_token_secret"].default is None
    for path in modules():
        source = path.read_text(encoding="utf-8")
        assert "SPATIAL_DO_TOKEN_SECRET=" not in source
    runtime = (REPO / "apps/spatial_server/do_runtime.py").read_text(encoding="utf-8")
    # Since Stage 5.7 the secret reaches the gateway through one reader: the environment,
    # else the key a provisioned desk generated for itself (`provision_runtime.py`).
    assert "read_token_secret" in runtime
    assert "GatewayNotConfigured" in runtime
    # And that reader invents nothing. A desk with neither has no secret, not a default.
    from pydantic import SecretStr

    from apps.spatial_server.provision_runtime import read_token_secret

    absent = settings.model_copy(
        update={
            "do_token_secret": None,
            "do_token_secret_path": REPO / "configs" / "no-such-token-secret",
        }
    )
    assert read_token_secret(absent) is None
    # Paired positive: a stated secret is read, so the line above is not passing because
    # the reader always returns `None`.
    stated = absent.model_copy(update={"do_token_secret": SecretStr("stated-in-the-unit-file")})
    assert read_token_secret(stated) == "stated-in-the-unit-file"


def test_the_undo_journal_stores_no_callable_and_no_path() -> None:
    """A reversal is data — a skill name and scalars — so replaying it is authorised."""
    source = (DO / "undo.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    annotations = [
        ast.unparse(node.annotation)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and node.annotation is not None
    ]
    assert len(annotations) >= 6
    for annotation in annotations:
        for banned in ("Callable", "Path", "Awaitable", "Any"):
            assert banned not in annotation, annotation


def test_every_registered_skill_declares_a_tier_and_at_least_one_capability() -> None:
    registry = SkillRegistry()
    register_builtin_skills(registry)
    specs = list(registry.specs())
    assert len(specs) >= 10
    for spec in specs:
        assert isinstance(spec.tier, RiskTier)
        assert spec.tier is not RiskTier.prohibited
        assert len(spec.capabilities) >= 1
        for capability in spec.capabilities:
            assert isinstance(capability, Capability)
        assert spec.description.strip() != ""
        if spec.tier is RiskTier.reversible:
            assert spec.reverser is not None, spec.name
        for name in spec.argument_schema:
            assert not name.startswith("_"), spec.name


def test_the_gateway_is_the_only_module_that_mints_or_verifies_a_token() -> None:
    offences: list[str] = []
    for path, tree in parsed():
        if path.name in {"tokens.py", "gateway.py"}:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                rendered = ast.unparse(node.func)
                if "TokenMinter" in rendered or rendered.endswith((".mint", "minter.verify")):
                    offences.append(f"{path}:{node.lineno} {rendered}")
            if isinstance(node, ast.ImportFrom) and node.module == "core.do.tokens":
                for alias in node.names:
                    if alias.name == "TokenMinter":
                        offences.append(f"{path}:{node.lineno} imports TokenMinter")
    assert offences == []
    # And the gateway really does both, so the exemption is not hiding an absence.
    gateway = (DO / "gateway.py").read_text(encoding="utf-8")
    assert "self._minter.mint(" in gateway
    assert "self._minter.verify(" in gateway


def test_no_module_in_core_do_holds_mutable_state_at_import_time() -> None:
    """Two desks in one process must not share a session, a handle or a journal."""
    offences: list[str] = []
    for path, tree in parsed():
        for node in tree.body:
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
                value = node.value
            if not targets:
                continue
            rendered = ast.unparse(value) if value is not None else ""
            if rendered.startswith(("{", "[", "set(", "dict(", "list(")) and rendered not in {
                "{}",
                "[]",
            }:
                names = [ast.unparse(target) for target in targets]
                # A frozen lookup table is fine, and so is `__all__`; a mutable
                # container that code could append to at runtime is not.
                if not all(
                    name.isupper() or name.startswith("__") for name in names
                ):
                    offences.append(f"{path}:{node.lineno} {names}")
    assert offences == []
