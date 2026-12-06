#!/usr/bin/env python3
"""Driver for the host-device memory-safety case study."""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent
CASE_STUDY = HERE.parent
REPO = CASE_STUDY.parent
PLUGIN = REPO / "NVGhidra"

CONDITIONS: dict[str, tuple[str, ...]] = {
    "device": ("CubinLoader",),
    "host": ("ElfLoader",),
    "both": ("CubinLoader", "ElfLoader"),
}

MCP_PORT = 8080                  # GhidraMCP's default
TOOL_NAME = "CodeBrowser"        # must match TOOL_NAME in _code_browser.tcd
TOOL_FILE = "_code_browser.tcd"

AGENT_HOME_NAME = "agent_home"
AGENT_CWD_NAME = "agent_cwd"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def die(msg: str) -> NoReturn:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def sha256(path: Path) -> str | None:
    """File hash for provenance (nvcc output differs between toolkits)."""
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def port_is_free(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) != 0


def http_get(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:   # noqa: S310 (localhost)
        return r.read().decode("utf-8", "replace")


def ghidra_version(gh: Path) -> str:
    """Ghidra's versioned application name, e.g. 'ghidra_12.1.2_PUBLIC'."""
    props = (gh / "Ghidra" / "application.properties").read_text()
    ver = re.search(r"^application\.version=(.+)$", props, re.M)
    rel = re.search(r"^application\.release\.name=(.+)$", props, re.M)
    if not ver:
        die(f"cannot read application.version from {gh}")
    name = f"ghidra_{ver.group(1).strip()}"
    return f"{name}_{rel.group(1).strip()}" if rel else name


def settings_leaf(settings_root: Path, versioned_name: str) -> Path:
    """The directory Ghidra will actually use for settings under ``settings_root``."""
    home = Path.home().resolve()
    root = settings_root.resolve()
    inside_home = root == home or home in root.parents
    name = "ghidra" if inside_home else f"{getpass.getuser()}-ghidra"
    return settings_root / name / versioned_name


def unzip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(dest)], check=True)


def rmtree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def load_prompt(prompt_md: Path) -> str:
    """prompt.md verbatim; the file holds the prompt and nothing else."""
    body = prompt_md.read_text().strip()
    if len(body) < 500:
        die(f"{prompt_md} looks truncated ({len(body)} chars)")
    return body


JSON_BLOCK = re.compile(r"```json\s*(.*?)\s*```", re.S)


def extract_finding(result_text: str) -> tuple[dict | None, str | None]:
    """The fenced JSON block the prompt asks for, as (parsed, error)."""
    blocks = JSON_BLOCK.findall(result_text or "")
    if not blocks:
        return None, "no fenced json block in reply"
    try:
        return json.loads(blocks[-1]), None
    except json.JSONDecodeError as e:
        return None, f"json block did not parse: {e}"


def seed_settings(settings_root: Path, versioned: str,
                  sass_zip: Path, mcp_zip: Path) -> Path:
    """Build a throwaway Ghidra settings tree and return its leaf directory."""
    leaf = settings_leaf(settings_root, versioned)
    (leaf / "Extensions").mkdir(parents=True, exist_ok=True)
    (leaf / "tools").mkdir(parents=True, exist_ok=True)
    unzip(sass_zip, leaf / "Extensions")
    unzip(mcp_zip, leaf / "Extensions")

    for manifest in (leaf / "Extensions").glob("*/Module.manifest"):
        if manifest.read_text().strip():
            manifest.write_text("")
    shutil.copy(HERE / TOOL_FILE, leaf / "tools" / TOOL_FILE)
    (leaf / "preferences").write_text("USER_AGREEMENT=ACCEPT\nSHOW_TIPS=false\n")
    return leaf


PROJECT_STATE = """<?xml version="1.0" encoding="UTF-8"?>
<PROJECT>
    <TOOL_MANAGER ACTIVE_WORKSPACE="Workspace">
        <WORKSPACE NAME="Workspace" ACTIVE="true" />
    </TOOL_MANAGER>
</PROJECT>
"""


def write_project_state(proj_dir: Path, proj_name: str) -> None:
    """Give the project a workspace so the GUI restores one on open."""
    rep = proj_dir / f"{proj_name}.rep"
    if not rep.is_dir():
        raise RuntimeError(f"no project repository at {rep}")
    (rep / "projectState").write_text(PROJECT_STATE)


def ghidra_env(base_env: dict, settings_root: Path, run_dir: Path,
               gui: bool) -> dict:
    """Environment that keeps Ghidra's settings, cache and temp inside the run directory."""
    vmargs = " ".join([
        f"-Dapplication.settingsdir={settings_root}",
        f"-Dapplication.cachedir={run_dir / 'ghidra_cache'}",
        f"-Dapplication.tempdir={run_dir / 'ghidra_tmp'}",
    ] + ([f"-Dghidra.defaulttool={TOOL_NAME}"] if gui else []))
    env = dict(base_env)
    env["GHIDRA_JAVA_OPTIONS"] = vmargs
    return env


def import_programs(gh: Path, condition: str, binary: Path, proj_dir: Path,
                    proj_name: str, env: dict, log_path: Path, timeout: int) -> None:
    """One analyzeHeadless import per loader the condition allows."""
    proj_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as lf:
        for loader in CONDITIONS[condition]:
            cmd = [str(gh / "support" / "analyzeHeadless"), str(proj_dir), proj_name,
                   "-import", str(binary), "-loader", loader]
            if loader == "ElfLoader":
                cmd += ["-scriptPath", str(PLUGIN / "ghidra_scripts"),
                        "-postScript", "ReportCudaLinks.java"]
            lf.write(f"\n$ {' '.join(cmd)}\n")
            lf.flush()
            r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                               timeout=timeout)
            if r.returncode != 0:
                raise RuntimeError(f"import failed ({loader}); see {log_path}")
        if condition == "both":
            cmd = [str(gh / "support" / "analyzeHeadless"), str(proj_dir), proj_name,
                   "-process", "*.cubin", "-recursive", "-noanalysis",
                   "-scriptPath", str(PLUGIN / "ghidra_scripts"),
                   "-postScript", "ReportCudaLinks.java"]
            lf.write(f"\n$ {' '.join(cmd)}\n")
            lf.flush()
            subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=timeout)


def launch_ghidra(gh: Path, gpr: Path, env: dict, log_path: Path) -> subprocess.Popen:
    """Start the Ghidra GUI on *gpr* with the case-study tool auto-opened."""
    cmd = [str(gh / "support" / "launch.sh"), "fg", "jdk", "Ghidra", "",
           env["GHIDRA_JAVA_OPTIONS"], "ghidra.GhidraRun", str(gpr)]
    lf = log_path.open("w")
    return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop_ghidra(proc: subprocess.Popen, grace: float = 20.0) -> None:
    """Kill the Ghidra process group and wait for the port to come back."""
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=grace)
    deadline = time.time() + grace
    while time.time() < deadline and not port_is_free(MCP_PORT):
        time.sleep(0.5)


PROGRAM_LINE = re.compile(r"^[* ]?\s*(\S+)\s+state=", re.M)


def mcp_programs(port: int) -> list[str]:
    return PROGRAM_LINE.findall(http_get(f"http://127.0.0.1:{port}/list_programs"))


def wait_for_mcp(port: int, proc: subprocess.Popen, timeout: float) -> list[str]:
    """Block until the MCP server answers with a non-empty program list."""
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Ghidra exited (rc={proc.returncode}) before the "
                               f"MCP server came up")
        try:
            names = mcp_programs(port)
            if names:
                return names
            last = "server up, no programs listed yet"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise RuntimeError(
                    "the running GhidraMCP has no /list_programs endpoint: the installed "
                    "plugin is upstream LaurieWired, not the multi-program fork "
                    "(github.com/Mitchell8903/GhidraMCP). Rebuild target/GhidraMCP-*.zip "
                    "from the fork.") from e
            last = str(e)
        except (urllib.error.URLError, OSError, ConnectionError) as e:
            last = str(e)
        time.sleep(1.0)
    raise RuntimeError(f"MCP server not ready after {timeout:.0f}s ({last})")


def check_visibility(condition: str, names: list[str]) -> None:
    """Assert the project holds what the condition requires."""
    cubins = [n for n in names if n.endswith(".cubin")]
    others = [n for n in names if not n.endswith(".cubin")]
    if condition == "device" and (not cubins or others):
        raise RuntimeError(f"device-only project should hold only cubins: {names}")
    if condition == "host" and (cubins or len(others) != 1):
        raise RuntimeError(f"host-only project should hold exactly one ELF: {names}")
    if condition == "both" and (not cubins or not others):
        raise RuntimeError(f"host+device project should hold both: {names}")


def write_mcp_config(path: Path, bridge: Path, python_cmd: list[str], port: int) -> None:
    path.write_text(json.dumps({
        "mcpServers": {
            "ghidra": {
                "command": python_cmd[0],
                "args": python_cmd[1:] + [str(bridge),
                                          "--ghidra-server", f"http://127.0.0.1:{port}/",
                                          "--transport", "stdio"],
            }
        }
    }, indent=2))


def run_agent(prompt: str, args: argparse.Namespace, mcp_cfg: Path, agent_home: Path,
              agent_cwd: Path, session_id: str, out_dir: Path) -> dict:
    for d in (agent_home, agent_cwd):
        rmtree(d)
        d.mkdir(parents=True)

    cmd = [args.claude, "-p", prompt,
           "--model", args.model,
           "--mcp-config", str(mcp_cfg), "--strict-mcp-config",
           "--allowedTools", "mcp__ghidra",
           "--output-format", "json",
           "--session-id", session_id,
           "--exclude-dynamic-system-prompt-sections"]
    if args.effort:
        cmd += ["--effort", args.effort]
    if args.mcp_only:
        cmd += ["--tools", ""]
    if args.max_budget_usd:
        cmd += ["--max-budget-usd", str(args.max_budget_usd)]

    env = dict(os.environ)
    env["CLAUDE_CONFIG_DIR"] = str(agent_home)
    env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
    env.pop("ANTHROPIC_MODEL", None)
    env.pop("CLAUDE_CODE_MAX_OUTPUT_TOKENS", None)

    proc = subprocess.run(cmd, cwd=str(agent_cwd), env=env, capture_output=True,
                          text=True, timeout=args.agent_timeout)

    (out_dir / "agent.stdout.json").write_text(proc.stdout)
    if proc.stderr.strip():
        (out_dir / "agent.stderr.txt").write_text(proc.stderr)

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"type": "driver_error",
                "error": "claude did not emit a JSON envelope",
                "stdout_head": proc.stdout[:2000]}


def usage_row(envelope: dict) -> dict:
    """The envelope fields that reach runs.csv."""
    u = envelope.get("usage") or {}
    return {
        "num_turns": envelope.get("num_turns"),
        "duration_ms": envelope.get("duration_ms"),
        "cost_usd": envelope.get("total_cost_usd"),
        "input_tokens": u.get("input_tokens"),
        "output_tokens": u.get("output_tokens"),
        "cache_creation_tokens": u.get("cache_creation_input_tokens"),
        "cache_read_tokens": u.get("cache_read_input_tokens"),
    }


def do_run(case: str, condition: str, rep: int, args: argparse.Namespace,
           prompt: str, ctx: dict) -> dict:
    run_id = f"{case}__{condition}__r{rep}"
    out_dir = args.out / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch / run_id
    rmtree(scratch)
    scratch.mkdir(parents=True)

    gh: Path = ctx["gh"]
    binary = CASE_STUDY / "testcases" / case / case
    proj_dir = scratch / "project"
    settings_root = scratch / "ghidra_settings"

    meta: dict = {
        "run_id": run_id, "case": case, "condition": condition, "rep": rep,
        "model": ctx["provenance"]["model"],
        "reasoning_effort": ctx["provenance"]["reasoning_effort"],
    }
    proc = None
    try:
        if not port_is_free(MCP_PORT):
            raise RuntimeError(f"port {MCP_PORT} is already in use -- another Ghidra "
                               f"(or a stale one) is running; runs must be sequential")

        seed_settings(settings_root, ctx["versioned"], ctx["sass_zip"], ctx["mcp_zip"])

        log(f"  import ({'+'.join(CONDITIONS[condition])})")
        import_env = ghidra_env(os.environ, settings_root, scratch, gui=False)
        import_programs(gh, condition, binary, proj_dir, run_id, import_env,
                        out_dir / "import.log", args.import_timeout)

        log("  launch ghidra")
        write_project_state(proj_dir, run_id)
        gui_env = ghidra_env(os.environ, settings_root, scratch, gui=True)
        proc = launch_ghidra(gh, proj_dir / f"{run_id}.gpr", gui_env,
                             out_dir / "ghidra.log")
        names = wait_for_mcp(MCP_PORT, proc, args.ghidra_timeout)
        check_visibility(condition, names)
        meta["programs"] = names
        log(f"  programs visible: {', '.join(names)}")

        if args.skip_agent:
            meta["status"] = "ghidra_ok"
        else:
            session_id = str(uuid.uuid4())
            mcp_cfg = scratch / "mcp.json"
            write_mcp_config(mcp_cfg, ctx["bridge"], ctx["bridge_python"], MCP_PORT)

            log(f"  agent ({args.model})")
            envelope = run_agent(prompt, args, mcp_cfg, args.scratch / AGENT_HOME_NAME,
                                 args.scratch / AGENT_CWD_NAME, session_id, out_dir)
            meta.update(usage_row(envelope))

            finding, parse_error = extract_finding(envelope.get("result", ""))
            meta["parse_error"] = parse_error
            if finding is not None:
                (out_dir / "finding.json").write_text(json.dumps(finding, indent=2))
            if bool(envelope.get("is_error")) or finding is None:
                meta["status"] = "agent_error"
            else:
                meta["status"] = "ok"
    except Exception as e:
        meta["status"] = "driver_error"
        meta["error"] = f"{type(e).__name__}: {e}"
        log(f"  FAILED: {meta['error']}")
    finally:
        if proc is not None:
            stop_ghidra(proc)
        if not args.keep_scratch:
            rmtree(scratch)

    return meta


CSV_FIELDS = ["run_id", "case", "condition", "rep", "status", "verdict", "n_findings",
              "type", "memory_space", "confidence", "evidence_host", "evidence_device",
              "model", "reasoning_effort",
              "programs", "num_turns", "duration_ms",
              "cost_usd", "input_tokens", "output_tokens", "cache_creation_tokens",
              "cache_read_tokens", "parse_error", "error"]


def csv_row(meta: dict, out_dir: Path) -> dict:
    finding_path = out_dir / meta["run_id"] / "finding.json"
    f: dict = {}
    if finding_path.exists():
        try:
            f = json.loads(finding_path.read_text())
        except json.JSONDecodeError:
            f = {}
    vulns = f.get("vulnerabilities") or []
    top = vulns[0] if vulns and isinstance(vulns[0], dict) else {}
    return {
        "run_id": meta["run_id"], "case": meta["case"], "condition": meta["condition"],
        "rep": meta["rep"], "status": meta.get("status"),
        "verdict": f.get("verdict"), "n_findings": len(vulns),
        "type": top.get("type"), "memory_space": top.get("memory_space"),
        "confidence": top.get("confidence"),
        "evidence_host": bool(top.get("evidence_host")),
        "evidence_device": bool(top.get("evidence_device")),
        "programs": " ".join(meta.get("programs") or []),
        **{k: meta.get(k) for k in ("model", "reasoning_effort",
                                    "num_turns", "duration_ms",
                                    "cost_usd", "input_tokens", "output_tokens",
                                    "cache_creation_tokens", "cache_read_tokens")},
        "parse_error": meta.get("parse_error"), "error": meta.get("error"),
    }


GOOD_STATUS = ("ok", "ghidra_ok")


def load_rows(out: Path) -> dict[str, dict]:
    """Rows of an existing runs.csv, for resuming."""
    path = out / "runs.csv"
    if not path.is_file():
        return {}
    with path.open(newline="") as fh:
        return {r["run_id"]: {k: r.get(k) for k in CSV_FIELDS}
                for r in csv.DictReader(fh) if r.get("run_id")}


def is_done(row: dict | None) -> bool:
    return bool(row) and row.get("status") in GOOD_STATUS


def rewrite_csv(out: Path, rows: dict[str, dict]) -> None:
    """Rewrite runs.csv in full, so a re-run replaces its row instead of appending."""
    with (out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows([rows[k] for k in sorted(rows)])


def resolve_context(args: argparse.Namespace) -> dict:
    gh_env = os.environ.get("GHIDRA_INSTALL_DIR")
    if not gh_env:
        die("set GHIDRA_INSTALL_DIR to a Ghidra 12.x install")
    gh = Path(gh_env).resolve()
    if not (gh / "support" / "analyzeHeadless").exists():
        die(f"{gh} does not look like a Ghidra install")
    if not os.environ.get("DISPLAY"):
        die("no DISPLAY: the MCP server lives in a Ghidra GUI plugin, so this needs "
            "an X display (WSLg provides one; otherwise run under Xvfb)")
    if shutil.which(args.claude) is None:
        die(f"{args.claude} not found on PATH")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        die("set ANTHROPIC_API_KEY: every run authenticates with it, so nothing from "
            "your own Claude Code login is carried into the experiment")

    versioned = ghidra_version(gh)
    sass_zips = sorted((PLUGIN / "dist").glob("*NVGhidra.zip"))
    if not sass_zips:
        die(f"no built extension in {PLUGIN / 'dist'} -- run NVGhidra/tools/build.sh")
    sass_zip = sass_zips[-1]
    if versioned.split("_")[1] not in sass_zip.name:
        die(f"{sass_zip.name} was not built for {versioned}; rebuild it")

    mcp_dir = Path(args.ghidramcp).resolve()
    mcp_zips = sorted((mcp_dir / "target").glob("GhidraMCP*.zip"))
    bridge = mcp_dir / "bridge_mcp_ghidra.py"
    if not mcp_zips or not bridge.exists():
        die(f"{mcp_dir} must hold target/GhidraMCP-*.zip and bridge_mcp_ghidra.py "
            f"(build it there, or pass --ghidramcp)")
    bridge_src = bridge.read_text(errors="replace")
    missing_tools = [t for t in ("list_programs", "use_program") if f"def {t}(" not in bridge_src]
    if missing_tools:
        die(f"{bridge} lacks {', '.join(missing_tools)}: this looks like upstream "
            f"LaurieWired/GhidraMCP. The host+device condition needs the multi-program "
            f"fork (github.com/Mitchell8903/GhidraMCP); point --ghidramcp at it.")

    bridge_python = args.bridge_python.split()
    if bridge_python[0] == "uv":
        if shutil.which("uv") is None:
            die("uv not found; install it or pass --bridge-python '<python-with-mcp>'")
    elif shutil.which(bridge_python[0]) is None:
        die(f"{bridge_python[0]} not found on PATH")

    for path in (args.out, args.scratch):
        if " " in str(path):
            die(f"path must not contain spaces (Ghidra's launcher splits VM args): {path}")
    if any(part.startswith(".") for part in args.scratch.parts):
        die(f"--scratch must not contain a dot-prefixed path element (Ghidra rejects "
            f"it as a project location): {args.scratch}")
    missing = [c for c in args.cases if not (CASE_STUDY / "testcases" / c / c).exists()]
    if missing:
        die(f"testcase binaries not built: {', '.join(missing)} (run case_study/build.sh)")

    return {
        "gh": gh, "versioned": versioned, "sass_zip": sass_zip,
        "mcp_zip": mcp_zips[-1], "bridge": bridge, "bridge_python": bridge_python,
        "provenance": {
            "model": args.model,
            "reasoning_effort": args.effort or "cli-default",
            "claude_cli": subprocess.run([args.claude, "--version"], capture_output=True,
                                         text=True).stdout.strip(),
            "mcp_only_tools": args.mcp_only,
            "max_budget_usd": args.max_budget_usd,
            "mcp_bridge_sha256": sha256(bridge),
            "ghidra": versioned,
            "sass_extension": sass_zip.name,
            "ghidramcp_extension": mcp_zips[-1].name,
            "driver_sha256": sha256(Path(__file__).resolve()),
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", default=None,
                   help="testcase ids (default: every built testcase)")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                   choices=list(CONDITIONS), help="visibility conditions to run")
    p.add_argument("--reps", type=int, default=3, help="repetitions per cell")
    p.add_argument("--model", default="claude-opus-4-8",
                   help="model id passed to claude --model")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"),
                   default=None,
                   help="reasoning effort passed to claude --effort; omitted means the "
                        "CLI default, which is what the GUI uses (recorded either way)")
    p.add_argument("--out", type=Path, default=CASE_STUDY / "results",
                   help="results directory (one subdirectory per run)")
    p.add_argument("--scratch", type=Path,
                   default=Path(tempfile.gettempdir()) / "case_study_scratch",
                   help="working directory for per-run projects and settings")
    p.add_argument("--ghidramcp", default=str(REPO.parent / "GhidraMCP"),
                   help="GhidraMCP checkout (needs target/*.zip and the bridge)")
    p.add_argument("--bridge-python", default="uv run --script",
                   help="command that runs the MCP bridge script")
    p.add_argument("--claude", default="claude", help="Claude Code executable")
    p.add_argument("--mcp-only", action=argparse.BooleanOptionalAction, default=True,
                   help="give the agent only Ghidra MCP tools, no built-in tools")
    p.add_argument("--max-budget-usd", type=float, default=None,
                   help="per-run spend cap passed to claude")
    p.add_argument("--agent-timeout", type=int, default=1800, help="seconds per agent run")
    p.add_argument("--import-timeout", type=int, default=900, help="seconds per import")
    p.add_argument("--ghidra-timeout", type=float, default=180.0,
                   help="seconds to wait for the MCP server to come up")
    p.add_argument("--skip-agent", action="store_true",
                   help="set up Ghidra and check visibility, but do not run the agent "
                        "(free smoke test of the harness itself)")
    p.add_argument("--force", action="store_true", help="re-run cells that already have results")
    p.add_argument("--keep-scratch", action="store_true", help="keep per-run scratch dirs")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = p.parse_args()

    if args.cases is None:
        args.cases = sorted(d.name for d in (CASE_STUDY / "testcases").iterdir()
                            if d.is_dir() and (d / d.name).exists())
        if not args.cases:
            die("no built testcases (run case_study/build.sh)")
    args.out = args.out.resolve()
    args.scratch = args.scratch.resolve()

    ctx = resolve_context(args)
    plan = [(c, cond, rep)
            for rep in range(1, args.reps + 1)
            for c in args.cases
            for cond in args.conditions]
    rows = load_rows(args.out)
    todo = [x for x in plan if args.force
            or not is_done(rows.get(f"{x[0]}__{x[1]}__r{x[2]}"))]

    print(f"cases      : {' '.join(args.cases)}")
    print(f"conditions : {' '.join(args.conditions)}")
    print(f"reps       : {args.reps}")
    print(f"model      : {args.model}")
    print(f"runs       : {len(todo)} to run, {len(plan) - len(todo)} already done")
    print(f"results    : {args.out}")
    for k, v in ctx["provenance"].items():
        print(f"  {k}: {v}")
    if args.dry_run:
        for case, cond, rep in todo:
            print(f"  would run {case}__{cond}__r{rep}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt(CASE_STUDY / "prompt.md")
    (args.out / "prompt.used.md").write_text(prompt)

    failures = 0
    for i, (case, cond, rep) in enumerate(todo, 1):
        log(f"[{i}/{len(todo)}] {case} / {cond} / rep {rep}")
        meta = do_run(case, cond, rep, args, prompt, ctx)
        status = meta.get("status")
        if status not in GOOD_STATUS:
            failures += 1
        log(f"  {status} ({meta.get('duration_ms', 0) or 0} ms, "
            f"${meta.get('cost_usd') or 0:.3f}, "
            f"cache_read={meta.get('cache_read_tokens')})")
        rows[meta["run_id"]] = csv_row(meta, args.out)
        rewrite_csv(args.out, rows)

    log(f"done: {len(todo) - failures}/{len(todo)} ok -> {args.out / 'runs.csv'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
