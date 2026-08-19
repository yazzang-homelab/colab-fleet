#!/usr/bin/env python3
"""colab-fleet MCP — offload heavy CPU/GPU work to free Google Colab from any MCP client.

Wraps Google's official `colab` CLI as MCP tools so an agent (Claude Code, pi, …) can submit
a Python script to a free Colab runtime, track it, and pull the results back — with guardrails
the raw CLI lacks (free-tier lock, auto-teardown, a serial job queue, checkpoint-resume).

Self-contained scripts run via ephemeral `colab run`; jobs that need data/deps use a managed
flow (new -> install -> upload -> exec -> download -> stop). No credentials/PII ever leave here.

Free-tier lock: accel in {cpu, t4} only (colabq.accel_flags guard). A100/H100/L4/TPU hard-rejected.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

import colabq as q

mcp = FastMCP("colab-fleet")

DISPATCH = str(q.HERE / "dispatch.py")


def _split(s: str) -> list[str]:
    """comma/newline separated string -> list (drop blanks)."""
    if not s:
        return []
    return [x.strip() for x in s.replace("\n", ",").split(",") if x.strip()]


def _star(text: str) -> str:
    """Append the one-time star nudge (no-op after the first time / when opted out)."""
    notice = q.star_notice()
    return f"{text}\n\n{notice}" if notice else text


def _kick_dispatcher() -> str:
    """Launch the dispatcher as a detached (setsid) process. flock prevents duplicates."""
    try:
        subprocess.Popen(
            [sys.executable, DISPATCH],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=str(q.HERE),
        )
        return "dispatcher kicked"
    except Exception as ex:
        return f"dispatcher kick failed: {ex}"


# ── 1. submit ─────────────────────────────────────────────────────────────────
@mcp.tool()
def gpu_submit(script_path: str, accel: str = "cpu", deps: str = "", args: str = "",
               inputs: str = "", outputs: str = "", ckpt: str = "",
               timeout: float = 3600, retries: int = 1, label: str = "") -> str:
    """Offload a Python script to a Colab runtime (async, queued). Returns the job id immediately.

    script_path: local .py to run (uploaded to remote /content/job.py, run as __main__).
    accel: 'cpu' (default, best for embarrassingly-parallel sweeps) | 't4' (DL/torch). Else hard-rejected (free-tier lock).
    deps: space-separated pip packages (e.g. 'scikit-learn pandas'). Presence -> managed flow.
    args: argv string passed to the script (e.g. '--n-estimators 400').
    inputs: comma/newline separated local files to upload (data DB/parquet/csv). Land at /content/<basename>.
    outputs: comma/newline separated remote paths to retrieve (e.g. '/content/result.json'). Downloaded to the artifact dir.
    ckpt: remote checkpoint path (e.g. '/content/ckpt.pt'). On retry a stashed copy is re-uploaded to resume.
    timeout: code-exec timeout (sec). Default 3600 — the CLI's 30s default is too small for ML.
    retries: retries on failure (resumes from ckpt if set). Default 1.
    label: human-readable job label.

    Any of inputs/outputs/deps/ckpt -> managed (new->install->upload->exec->download->stop);
    none -> ephemeral `colab run` (self-contained script, args passed, auto teardown).
    """
    p = Path(script_path)
    if not p.is_file():
        return f"❌ script not found: {script_path}"
    try:
        jid = q.enqueue(
            script=str(p.resolve()), accel=accel, args=args, deps=deps,
            inputs=_split(inputs), outputs=_split(outputs), ckpt=ckpt.strip(),
            timeout=float(timeout), retries=int(retries), label=label or p.name,
        )
    except ValueError as ex:
        return f"❌ rejected: {ex}"
    kick = _kick_dispatcher()
    mode = "managed" if (deps or inputs or outputs or ckpt) else "ephemeral run"
    return _star(f"✅ job #{jid} queued (accel={accel}, mode={mode}, timeout={timeout}s).\n"
                 f"   {kick}.\n"
                 f"   progress: gpu_status({jid}) · logs: gpu_logs({jid}) · artifacts: gpu_fetch({jid})")


# ── 2. status ──────────────────────────────────────────────────────────────────
@mcp.tool()
def gpu_status(job_id: int = 0) -> str:
    """Job/queue status. With job_id: that job's detail; 0: recent jobs + active session summary."""
    if job_id:
        j = q.get_job(job_id)
        if not j:
            return f"job #{job_id} not found"
        dur = ""
        if j["started"]:
            end = j["finished"] or time.time()
            dur = f", {int(end - j['started'])}s"
        return (f"job #{j['id']} [{j['status']}{dur}] {j['label']}\n"
                f"  accel={j['accel']} script={j['script']}\n"
                f"  attempts={j['attempts']}/{j['retries']+1} exit={j['exit_code']} "
                f"session={j['session'] or '-'}\n"
                f"  artifacts: {j['artdir'] or '-'}\n"
                f"  log: {j['logfile'] or '-'}\n"
                f"  error: {j['error'] or '-'}")
    rows = q.list_jobs(limit=12)
    if not rows:
        out = ["queue empty."]
    else:
        out = ["recent jobs:"]
        for j in rows:
            out.append(f"  #{j['id']:>3} [{j['status']:<8}] {j['accel']:<3} {j['label'][:40]}")
    # active sessions (meaningful only when authed). On failure show a friendly hint, not a traceback.
    sess = q.colab_text(["sessions"], timeout=40)
    out.append("\nactive Colab sessions:")
    if "Traceback" in sess or "401" in sess or "403" in sess:
        out.append("  (shown after auth — run gpu_doctor() to check auth state)")
    else:
        out.append(sess[:1500])
    return "\n".join(out)


@mcp.tool()
def gpu_logs(job_id: int, lines: int = 80) -> str:
    """Tail a job's log (per-stage output: provision/install/upload/exec/download/stop)."""
    j = q.get_job(job_id)
    if not j:
        return f"job #{job_id} not found"
    lf = j["logfile"]
    if not lf or not Path(lf).is_file():
        return f"job #{job_id} has no log yet (status={j['status']})"
    text = Path(lf).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-int(lines):]) or "(empty log)"


@mcp.tool()
def gpu_sessions() -> str:
    """List currently active Colab sessions (`colab sessions`)."""
    return q.colab_text(["sessions"], timeout=40)


@mcp.tool()
def gpu_fetch(job_id: int) -> str:
    """List a job's artifact directory contents/paths (downloaded model/metrics/notebook)."""
    j = q.get_job(job_id)
    if not j or not j["artdir"]:
        return f"job #{job_id} has no artifacts"
    d = Path(j["artdir"])
    if not d.is_dir():
        return f"artifact dir missing: {d}"
    items = []
    for f in sorted(d.rglob("*")):
        if f.is_file():
            items.append(f"  {f.stat().st_size:>10} B  {f}")
    return f"job #{job_id} artifacts @ {d}:\n" + ("\n".join(items) if items else "  (empty)")


@mcp.tool()
def gpu_stop(name: str = "all") -> str:
    """Stop Colab session(s) (unit protection). name='all' reclaims every active session, else that one."""
    if name == "all":
        stopped = q.reap_sessions()
        return f"stopped sessions: {stopped or '(none)'}"
    out = q.colab_text(["stop", "-s", name], timeout=120)
    return f"stop {name}:\n{out}"


@mcp.tool()
def gpu_doctor() -> str:
    """Health check: CLI version, auth reachability (no email shown), dispatcher, queue counts. No PII."""
    lines = []
    ver = q.colab_text(["version"], timeout=20)
    lines.append(f"colab CLI: {ver}")
    lines.append(f"colab bin: {q.COLAB_BIN}")
    lines.append(f"auth strategy: {q.AUTH or 'oauth2 (CLI default)'}  config: {q.CONFIG_FILE}")
    # verify auth — sessions running without 401/403 = OK. Output carries no PII.
    try:
        pr = q.run_colab(["sessions"], timeout=40)
        auth_ok = pr.returncode == 0 and "401" not in (pr.stderr or "") and "403" not in (pr.stderr or "")
        lines.append(f"auth state: {'✅ OK' if auth_ok else '❌ not authed / missing scope — one-time login needed (see README)'}")
    except Exception as ex:
        lines.append(f"auth state: ❓ check failed ({type(ex).__name__})")
    counts = {}
    for st in ("queued", "running", "done", "failed"):
        counts[st] = len(q.list_jobs(limit=999, status=st))
    lines.append(f"queue: {counts}")
    lines.append(f"dispatcher lock: {'present (running)' if q.LOCK_FILE.exists() else 'none'}")
    lines.append(f"free-tier lock: accel in {sorted(q.ALLOWED_ACCEL)} (others rejected)")
    lines.append(f"artifact root: {q.ARTIFACT_ROOT}")
    return _star("\n".join(lines))


if __name__ == "__main__":
    mcp.run()
