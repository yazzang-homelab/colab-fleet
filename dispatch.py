#!/usr/bin/env python3
"""colab-fleet dispatcher — drains the SQLite queue serially (free tier ~= 1 GPU session).

Run mode is chosen automatically:
- jobs with inputs/deps/outputs/ckpt  -> managed flow:
  new -> install(deps) -> upload(script+inputs[+ckpt resume]) -> exec(stdin runner injects argv)
  -> download(outputs+ckpt) -> stop (always).
- self-contained scripts (no extra inputs/deps) -> ephemeral `colab run` (args passed, auto teardown).

Checkpoint-resume: after each attempt the remote ckpt is pulled to artdir/_ckpt and re-uploaded
before a retry -> a job can resume across the 12h / 90-min session caps (no interactive Drive/GCS).

The CLI's default --timeout 30s is fatal for ML, so the job timeout is passed large to exec/run.
"""
from __future__ import annotations

import fcntl
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import colabq as q

OK_SENTINEL = "__COLAB_FLEET_OK__"  # runner prints this on clean exit -> exec success (IPython exits 0 even on error)


def _log(job_id: int, logfile: Path, phase: str, text: str = "") -> None:
    line = f"\n===== [{phase}] {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n{text}\n"
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(line)


def _colab(job_id: int, logfile: Path, args: list[str], timeout: float,
           input_text: str | None = None) -> subprocess.CompletedProcess:
    """colab call + log. Pipes input_text to stdin when given."""
    e = dict(os.environ)
    e["PATH"] = q._bin_dirs() + os.pathsep + e.get("PATH", "")
    full = q.base_cmd() + args
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout,
                           input=input_text, env=e)
    except subprocess.TimeoutExpired as ex:
        _log(job_id, logfile, f"colab {args[0]} TIMEOUT", f"exceeded {timeout}s\n{ex}")
        raise
    tail = ((p.stdout or "")[-4000:]) + (("\n[stderr]\n" + (p.stderr or "")[-4000:]) if p.stderr else "")
    _log(job_id, logfile, f"colab {args[0]} (exit {p.returncode})", tail)
    return p


def _runner_code(remote_script: str, args: str) -> str:
    """stdin runner that runs the uploaded script as __main__ with injected argv."""
    argv = ["job.py"] + shlex.split(args or "")
    # In the IPython kernel `raise SystemExit(0)` leaves noisy stderr, so absorb a clean
    # exit (0/None) and re-raise only real failures (preserve exec return code).
    return (
        "import sys, runpy\n"
        f"sys.argv = {argv!r}\n"
        "try:\n"
        f"    runpy.run_path({remote_script!r}, run_name='__main__')\n"
        f"    print({OK_SENTINEL!r})\n"
        "except SystemExit as _e:\n"
        "    if _e.code not in (0, None, '0'):\n"
        "        raise\n"
        f"    print({OK_SENTINEL!r})\n"
    )


def _run_managed(job: dict, logfile: Path, artdir: Path) -> int:
    import json
    jid = job["id"]
    sess = f"cf-{jid}"
    inputs = json.loads(job["inputs"] or "[]")
    outputs = json.loads(job["outputs"] or "[]")
    deps = (job["deps"] or "").split()
    ckpt = (job["ckpt"] or "").strip()
    flags = q.accel_flags(job["accel"])
    q.update_job(jid, session=sess)

    q.reap_sessions(keep={sess})
    try:
        # 1. provision
        r = _colab(jid, logfile, ["new", "-s", sess, *flags], timeout=420)
        if r.returncode != 0:
            raise RuntimeError(f"provision failed (exit {r.returncode}) — check availability/auth")
        # 2. deps
        if deps:
            di = _colab(jid, logfile, ["install", "-s", sess, *deps], timeout=900)
            if di.returncode != 0:
                raise RuntimeError("dependency install failed")
        # 3. upload script + inputs (upload failure = abort; ignoring it misreports as 'no such file')
        us = _colab(jid, logfile, ["upload", "-s", sess, job["script"], "/content/job.py"], timeout=420)
        if us.returncode != 0:
            raise RuntimeError("job.py upload failed")
        for src in inputs:
            base = Path(src).name
            sz = os.path.getsize(src) if os.path.exists(src) else 0
            if sz > 80 * 1024 * 1024:
                _log(jid, logfile, "WARN-UPLOAD-SIZE",
                     f"{base} = {sz/1e6:.0f}MB > 80MB — colab upload (Jupyter API) may 500. "
                     "Shrink to a subset / date filter.")
            up = _colab(jid, logfile, ["upload", "-s", sess, src, f"/content/{base}"], timeout=1800)
            if up.returncode != 0:
                raise RuntimeError(f"input upload failed: {base} ({sz/1e6:.0f}MB) — subset large files")
        # 4. resume: re-upload a saved checkpoint if present
        if ckpt:
            saved = artdir / "_ckpt" / Path(ckpt).name
            if saved.exists():
                _colab(jid, logfile, ["upload", "-s", sess, str(saved), ckpt], timeout=600)
                _log(jid, logfile, "resume", f"restored checkpoint: {saved} -> {ckpt}")
        # 5. execute (argv-injecting runner via stdin)
        p = _colab(jid, logfile, ["exec", "-s", sess, "--timeout", str(job["timeout"])],
                   timeout=job["timeout"] + 180, input_text=_runner_code("/content/job.py", job["args"]))
        # IPython kernel exits 0 even when the script raised -> judge success by sentinel
        combined = (p.stdout or "") + "\n" + (p.stderr or "")
        rc = 0 if (p.returncode == 0 and OK_SENTINEL in combined) else (p.returncode or 1)
        if rc != 0:
            _log(jid, logfile, "EXEC-ERROR", "remote script exited via exception (no sentinel). See stderr above.")
        # 6. retrieve outputs
        for rpath in outputs:
            local = artdir / Path(rpath).name
            try:
                _colab(jid, logfile, ["download", "-s", sess, rpath, str(local)], timeout=900)
            except Exception as ex:
                _log(jid, logfile, "download FAIL", f"{rpath}: {ex}")
        # 6b. stash ckpt (regardless of success — for next attempt resume)
        if ckpt:
            (artdir / "_ckpt").mkdir(parents=True, exist_ok=True)
            try:
                _colab(jid, logfile, ["download", "-s", sess, ckpt, str(artdir / "_ckpt" / Path(ckpt).name)], timeout=600)
            except Exception:
                pass
        # 7. export the session as a reproducible notebook
        try:
            _colab(jid, logfile, ["log", "-s", sess, "-o", str(artdir / "session.ipynb")], timeout=120)
        except Exception:
            pass
        return rc
    finally:
        try:
            _colab(jid, logfile, ["stop", "-s", sess], timeout=120)
        except Exception:
            pass


def _run_ephemeral(job: dict, logfile: Path, artdir: Path) -> int:
    """Self-contained script — colab run (fresh VM, args passed, auto teardown)."""
    jid = job["id"]
    flags = q.accel_flags(job["accel"])
    extra = shlex.split(job["args"] or "")
    p = _colab(jid, logfile, ["run", *flags, "--timeout", str(job["timeout"]),
                              job["script"], *extra],
               timeout=job["timeout"] + 300)
    # save run stdout (script output) as an artifact
    (artdir / "stdout.txt").write_text(p.stdout or "", encoding="utf-8")
    return p.returncode


def process(job: dict) -> None:
    import json
    jid = job["id"]
    artdir = q.artifact_dir(jid)
    logfile = q.LOG_ROOT / f"job-{jid}.log"
    q.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    q.update_job(jid, logfile=str(logfile), artdir=str(artdir))
    _log(jid, logfile, "START", f"label={job['label']} accel={job['accel']} attempt={job['attempts']} script={job['script']}")

    managed = bool(json.loads(job["inputs"] or "[]") or json.loads(job["outputs"] or "[]")
                   or (job["deps"] or "").strip() or (job["ckpt"] or "").strip())
    try:
        rc = _run_managed(job, logfile, artdir) if managed else _run_ephemeral(job, logfile, artdir)
        if rc == 0:
            q.update_job(jid, status="done", exit_code=0, finished=time.time(), error="")
            _log(jid, logfile, "DONE", f"artifacts: {artdir}")
        else:
            _fail_or_retry(job, logfile, rc, f"non-zero exit {rc}")
    except subprocess.TimeoutExpired:
        _fail_or_retry(job, logfile, 124, "timeout")
    except ValueError as ex:  # guard rejection etc.
        q.update_job(jid, status="failed", exit_code=2, finished=time.time(), error=str(ex))
        _log(jid, logfile, "GUARD-REJECT", str(ex))
    except Exception as ex:
        _fail_or_retry(job, logfile, 1, f"{type(ex).__name__}: {ex}")


def _fail_or_retry(job: dict, logfile: Path, rc: int, msg: str) -> None:
    jid = job["id"]
    if job["attempts"] < job["retries"] + 1:  # retry budget (ckpt resume)
        q.requeue(jid)
        q.update_job(jid, error=msg, exit_code=rc)
        _log(jid, logfile, "REQUEUE", f"{msg} — will retry (attempt {job['attempts']}/{job['retries']+1})")
    else:
        q.update_job(jid, status="failed", exit_code=rc, finished=time.time(), error=msg)
        _log(jid, logfile, "FAILED", msg)


def drain() -> int:
    """Process serially until the queue is empty. Returns job count handled."""
    n = 0
    while True:
        job = q.claim_next()
        if not job:
            break
        process(job)
        n += 1
    # reclaim orphan sessions before exit (belt-and-suspenders)
    q.reap_sessions()
    return n


def main() -> int:
    q._ensure_dirs()
    lock_fd = open(q.LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dispatcher already running — exiting.", file=sys.stderr)
        return 0
    try:
        total = 0
        # drain, then re-check once (mitigates submit race)
        while True:
            done = drain()
            total += done
            time.sleep(2)
            if not q.list_jobs(limit=1, status="queued"):
                break
        print(f"dispatcher done — processed {total} job(s).")
        return 0
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


if __name__ == "__main__":
    raise SystemExit(main())
