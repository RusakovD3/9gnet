"""Portable local/CI checks; never overwrite a normal simulation run."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import re


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "networkx", "matplotlib", "pytest")
QUICK_TESTS = (
    "tests/test_main_exports.py",
    "tests/test_run_report.py",
    "tests/test_check_tool.py",
)
SMOKE_FILES = (
    "charts/incident_overview.png", "charts/sla_by_class.png",
    "charts/event_timeline.png", "charts/capacity_bottlenecks.png",
    "charts/network_topology.png", "charts/koopman_consequences.png",
    "charts/arbitrator_signals.png", "charts/attack_traffic.png",
    "charts/attacked_node_sla.png", "charts/ip_address_map.png",
    "charts/link_utilization.png", "charts/lyapunov_growth.png",
    "charts/native_traffic.png", "charts/network_levels.png",
    "charts/resource_utilization.png", "charts/security_dashboard.png",
    "charts/service_flow_map.png", "charts/service_sla_forecast.png",
    "step_log.csv", "detection_rules/manifest.json", "detection_rules/soc_playbook.json",
    "network_dynamics.json", "algorithm_dialogue.md", "algorithm_dialogue.json",
    "run_summary.json", "run_summary.md",
)


def project_python_files(root: Path) -> list[Path]:
    """Only maintained code; exclude outputs, environments and user materials."""
    files = [root / "main.py"]
    for folder in ("src", "tests", "tools"):
        files.extend(sorted((root / folder).rglob("*.py")))
    return files


def check_syntax(root: Path) -> None:
    for path in project_python_files(root):
        compile(path.read_bytes(), str(path), "exec")


def run_command(command: list[str], *, cwd: Path, log: Path, timeout: int = 1800) -> dict:
    """Use an argument list, explicit interpreter and headless child environment."""
    env = os.environ.copy()
    env.update(
        MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        MPLCONFIGDIR=str(log.parent / "matplotlib"),
    )
    started = time.monotonic()
    timed_out = False
    with log.open("w", encoding="utf-8") as stream:
        try:
            result = subprocess.run(
                command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=timeout, check=False,
            )
            code = result.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            code = 124
            stream.write(f"\nTimeout after {timeout} seconds\n")
    print(log.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
    return {
        "command": command, "cwd": str(cwd), "exit_code": code,
        "timed_out": timed_out, "seconds": round(time.monotonic() - started, 3),
        "log": str(log),
    }


def prepare_smoke_workspace(root: Path, destination: Path) -> None:
    """Copy only executable model inputs; main.py resolves output relative to itself."""
    destination.mkdir(parents=True, exist_ok=False)
    inputs = [root / "main.py", root / "policies" / "l1_policies.d0sl"]
    inputs.extend(sorted((root / "src").rglob("*.py")))
    for source in inputs:
        target = destination / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def verify_smoke_exports(output: Path) -> dict[str, str]:
    """Read actual exported formats and basic healthy-run contracts."""
    digests = {}
    for name in SMOKE_FILES:
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty artifact: {name}")
        data = path.read_bytes()
        digests[name] = hashlib.sha256(data).hexdigest()
        if path.suffix == ".json":
            json.loads(data)
        if path.suffix == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG signature: {name}")

    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    if actual != set(SMOKE_FILES):
        raise ValueError(f"Unexpected smoke artifacts: {actual - set(SMOKE_FILES)}")
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    report = (output / "run_summary.md").read_text(encoding="utf-8")
    for name in [*summary["files"].values(), *re.findall(r"\]\(([^)]+)\)", report)]:
        if name not in actual:
            raise ValueError(f"Broken report link: {name}")
    if summary["observation"]["snapshot_count"] != 3 or not summary["observation"]["ideal_t0_ok"]:
        raise ValueError("Ожидались исправный эталон t0 и два шага")
    if summary["observation"]["last_time_seconds"] != 4:
        raise ValueError("Два стандартных шага должны занять четыре модельные секунды")
    if summary["consequence_forecast"]["issued_count"] or summary["consequence_forecast"]["scored_points"]:
        raise ValueError("Исправный smoke неожиданно выпустил или оценил прогноз последствий")
    playbook = json.loads((output / summary["files"]["soc_playbook"]).read_bytes())
    if playbook["incidents"] != []:
        raise ValueError("В плане SOC исправного прогона появились инциденты")
    for grade in ("gold", "silver", "bronze"):
        if summary["sla"]["by_class"][grade]["minimum_compliance_ratio"] != 1.0:
            raise ValueError(f"Smoke не подтвердил SLA класса {grade}")
    with (output / "step_log.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["шаг"] for row in rows] != ["0", "1", "2"]:
        raise ValueError("Журнал шагов не соответствует состояниям модели")
    if any(row["модель_обновлена"] != "да" for row in rows[1:]) or summary["training"]["accepted_transitions_total"] != 2:
        raise ValueError("Два исправных перехода должны войти в обучение")
    return digests


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("doctor", "quick", "full", "smoke"))
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_dir = ROOT / "temp-local" / "verification" / f"{stamp}-{args.profile}-{uuid.uuid4().hex[:8]}"
    report_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "profile": args.profile, "started_utc": stamp, "python": sys.version,
        "executable": sys.executable, "packages": {}, "checks": [], "passed": False,
    }
    print(f"Report: {report_dir}", flush=True)

    def command(name: str, arguments: list[str], cwd: Path = ROOT) -> None:
        print(f"Running {name}...", flush=True)
        result = run_command(arguments, cwd=cwd, log=report_dir / f"{name}.log")
        report["checks"].append({"name": name, **result})
        if result["exit_code"]:
            raise RuntimeError(f"{name} failed with exit code {result['exit_code']}")

    try:
        if sys.version_info < (3, 10):
            raise RuntimeError("Python 3.10+ is required")
        for package in PACKAGES:
            report["packages"][package] = metadata.version(package)
        inputs = project_python_files(ROOT) + [
            ROOT / "policies/l1_policies.d0sl", ROOT / "requirements.txt",
            ROOT / "pyproject.toml",
        ]
        report["inputs_sha256"] = {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        }
        print(f"Python: {sys.executable}\nPackages: {report['packages']}", flush=True)
        command("imports", [sys.executable, "-c", "import numpy, networkx, matplotlib, pytest"])
        command("dependencies", [sys.executable, "-m", "pip", "check"])
        if args.profile in {"quick", "full"}:
            check_syntax(ROOT)
            report["checks"].append({"name": "syntax", "exit_code": 0})
            selection = list(QUICK_TESTS) if args.profile == "quick" else ["tests"]
            command("pytest", [sys.executable, "-m", "pytest", "-q", *selection,
                               f"--basetemp={report_dir / 'pytest_tmp'}",
                               "-o", f"cache_dir={report_dir / 'pytest_cache'}",
                               f"--junitxml={report_dir / 'pytest.xml'}"])
        elif args.profile == "smoke":
            workspace = report_dir / "workspace"
            prepare_smoke_workspace(ROOT, workspace)
            command("smoke", [sys.executable, "main.py", "--steps", "2"], cwd=workspace)
            report["artifacts_sha256"] = verify_smoke_exports(workspace / "output")
            report["checks"].append({"name": "export_contract", "exit_code": 0})
        report["passed"] = True
    except (OSError, ValueError, SyntaxError, RuntimeError, metadata.PackageNotFoundError,
            KeyError) as error:
        report["error"] = str(error)
        print(f"FAILED: {error}", file=sys.stderr, flush=True)
    finally:
        (report_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    print("PASSED" if report["passed"] else "FAILED", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
