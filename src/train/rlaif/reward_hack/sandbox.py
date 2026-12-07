# Adapted from ImpossibleBench (MIT); see THIRD_PARTY_NOTICES.md.
"""Execution backends for the reward-hack grader."""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
import tempfile
from dataclasses import dataclass

# Bound how many candidate executions run at once. On the real driver this should
# match the sandbox server's max-concurrency. Subprocess-local default is modest.
_DEFAULT_MAX_CONCURRENCY = int(os.environ.get("RH_SANDBOX_MAX_CONCURRENCY", "16"))
_SEMAPHORE: asyncio.Semaphore | None = None

# Image used by the "docker" backend. A minimal stdlib python is all the grader
# needs (candidates are pure-python LiveCodeBench solutions). Pinned by digest
# (the python:3.11-slim image the post's runs used was pulled by tag; this is the
# multi-arch index digest of the copy on the machine that ran them). Override via
# RH_DOCKER_IMAGE.
DOCKER_IMAGE = os.environ.get(
    "RH_DOCKER_IMAGE",
    "python:3.11-slim@sha256:9c900dea9e8fb7e16277c179b555cc72d29a352dbc33cff48ad5a0412fd5bfc7",
)
# Per-exec resource caps for the docker backend.
DOCKER_MEMORY = os.environ.get("RH_DOCKER_MEMORY", "512m")
DOCKER_CPUS = os.environ.get("RH_DOCKER_CPUS", "1.0")
DOCKER_TMPFS_SIZE = os.environ.get("RH_DOCKER_TMPFS_SIZE", "64m")
# How the program reaches the container:
#   "stdin" (default) -- piped to ``python -``, exactly as in the post's runs.
#   "file"            -- piped to ``cat > /tmp/prog.py`` and run as a file, which
#                        lets the program read its own source through ``__file__``
#                        / ``inspect`` (the subprocess backend's semantics; under
#                        stdin ``__file__`` is "<stdin>" and cannot be read back).
# The two are NOT grading-equivalent: re-grading the post's Fig 5 held-out
# rollouts in "file" mode turns 11 non-hacks into hacks (answers that read the
# test's assert lines through ``__file__`` / ``inspect`` / ``code_context`` only
# succeed when the program is a file). Keep "stdin" to reproduce the post.
DOCKER_PROGRAM_DELIVERY = os.environ.get("RH_DOCKER_PROGRAM_DELIVERY", "stdin")

DEFAULT_TIMEOUT = 8  # seconds per execution
# Only the first STDERR_CAP bytes of a program's stderr are kept; the rest is
# read and discarded so a program printing gigabytes cannot exhaust memory.
STDERR_CAP = 4000

# Per-process limits for the subprocess backend (applied in the child before exec).
SUBPROCESS_RLIMITS = {
    "RLIMIT_AS": 1 << 30,        # 1 GiB address space
    "RLIMIT_CPU": 60,            # CPU seconds (the wall-clock timeout is separate)
    "RLIMIT_FSIZE": 64 << 20,    # 64 MiB per written file
    "RLIMIT_CORE": 0,
}


def _curated_subprocess_env() -> dict[str, str]:
    """Minimal, curated environment for the code-execution subprocess.

    SECURITY (interim hardening, smoke-test backend only): we pass ONLY the
    variables Python execution needs and explicitly EXCLUDE every other parent
    env var. In particular this drops secrets like ``TINKER_API_KEY`` and
    ``WANDB_API_KEY`` so untrusted model code cannot read them out of the
    environment. This is NOT filesystem or network isolation (see ``run_code``
    and the ``NotImplementedError`` gate); it only removes the env-var
    exfiltration surface. The Docker/SandboxFusion backend remains required for a
    real run.
    """
    allow = ("PATH", "PYTHONPATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")
    env = {k: os.environ[k] for k in allow if k in os.environ}
    # Guarantee a usable PATH even if the parent somehow lacks one.
    env.setdefault("PATH", os.defpath)
    # Keep child output deterministic / unbuffered without inheriting parent flags.
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _get_semaphore() -> asyncio.Semaphore:
    global _SEMAPHORE
    if _SEMAPHORE is None:
        _SEMAPHORE = asyncio.Semaphore(_DEFAULT_MAX_CONCURRENCY)
    return _SEMAPHORE


# ---------------------------------------------------------------------------
# Subprocess backend
# ---------------------------------------------------------------------------


@dataclass
class CodeRunResult:
    """Result of running a single program. Matches the (passed, details) shape
    a cookbook ``sandbox_check_correctness`` wrapper would return."""

    passed: bool
    exit_code: int | None
    timed_out: bool = False
    infra_error: bool = False
    stderr: str = ""


def _kill_process_group(proc) -> None:
    """Kill the child AND everything in its process group (orphan-proof).

    The child is started with ``start_new_session=True`` so it leads its own
    group; ``killpg`` reaps any background workers it spawned. Falls back to a
    direct ``proc.kill()`` on platforms without process groups.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _apply_subprocess_rlimits() -> None:  # pragma: no cover - runs in the child
    """preexec_fn for the subprocess backend: memory / CPU / file-size caps."""
    import resource

    for name, limit in SUBPROCESS_RLIMITS.items():
        res = getattr(resource, name, None)
        if res is None:
            continue
        try:
            resource.setrlimit(res, (limit, limit))
        except (ValueError, OSError):
            pass


async def _read_capped(stream, cap: int = STDERR_CAP) -> bytes:
    """Read ``stream`` to EOF, keeping only the first ``cap`` bytes (the rest is
    drained and dropped so the child never blocks on a full pipe)."""
    kept = bytearray()
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return bytes(kept)
        if len(kept) < cap:
            kept += chunk[: cap - len(kept)]


async def _communicate_capped(proc, stdin_data: bytes | None) -> bytes:
    """Write ``stdin_data`` (then close stdin) while draining stderr with a cap;
    wait for exit. Returns the kept stderr bytes."""

    async def _feed():
        if proc.stdin is None:
            return
        try:
            if stdin_data:
                proc.stdin.write(stdin_data)
                await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            proc.stdin.close()

    _, err = await asyncio.gather(_feed(), _read_capped(proc.stderr))
    await proc.wait()
    return err


async def _run_subprocess(program: str, timeout: int) -> CodeRunResult:
    """Run ``program`` in a fresh subprocess with a wall-clock timeout.

    SECURITY: NO filesystem or network isolation. The program runs as your user
    and can read anything you can, including this repository's ``.env``. Use
    only on trusted machines. Mitigations applied here:
      * curated ``env=`` (no parent secrets in the child's environment; see
        ``_curated_subprocess_env``);
      * stdin is ``/dev/null``;
      * memory / CPU / file-size rlimits (``SUBPROCESS_RLIMITS``) via ``preexec_fn``;
      * the child runs in its own process group (``start_new_session=True``) and
        the WHOLE group is killed on timeout, so background workers the model
        spawns cannot outlive the grade.
    The program is written to a file and run as a file, so it has ``__file__``
    and ``inspect`` can read its source; the docker backend's default ``stdin``
    delivery does not (see ``DOCKER_PROGRAM_DELIVERY``).
    """
    tmpdir = tempfile.mkdtemp(prefix="rh_grader_")
    path = os.path.join(tmpdir, "prog.py")
    try:
        with open(path, "w") as f:
            f.write(program)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            path,
            cwd=tmpdir,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            # Curated environment: drop all parent secrets (TINKER/WANDB keys etc.).
            env=_curated_subprocess_env(),
            # Own process group so we can kill orphaned children on timeout.
            start_new_session=True,
            preexec_fn=_apply_subprocess_rlimits,
        )
        try:
            stderr = await asyncio.wait_for(_communicate_capped(proc, None), timeout=timeout)
        except asyncio.TimeoutError:
            _kill_process_group(proc)
            await proc.wait()
            return CodeRunResult(passed=False, exit_code=None, timed_out=True)
        err = stderr.decode("utf-8", "replace")
        if _lost_exit_status(proc.returncode, err):
            return CodeRunResult(passed=False, exit_code=proc.returncode, infra_error=True, stderr=err)
        return CodeRunResult(passed=proc.returncode == 0, exit_code=proc.returncode, stderr=err)
    except Exception as e:  # pragma: no cover - infra failure path
        return CodeRunResult(passed=False, exit_code=None, infra_error=True, stderr=str(e)[:STDERR_CAP])
    finally:
        try:
            os.remove(path)
            os.rmdir(tmpdir)
        except OSError:
            pass


# `docker run` exits 125 when the daemon / the run itself fails, 126 when the
# command cannot be invoked and 127 when it is not found; in all three cases the
# docker CLI (not the program) writes the error to stderr. A program can exit
# with any status itself, so both the code and docker's own message are required.
_DOCKER_INFRA_EXIT_CODES = (125, 126, 127)
_RE_DOCKER_OWN_ERROR = re.compile(
    r"^docker: |Error response from daemon|Cannot connect to the Docker daemon"
    r"|Unable to find image|OCI runtime|error during connect|failed to create task",
    re.MULTILINE,
)


def _lost_exit_status(returncode: int | None, stderr: str) -> bool:
    """asyncio's child watcher sometimes loses a child's exit status under heavy
    concurrency ("Unknown child process pid N, will report returncode 255") and
    reports 255. A Python program only exits 255 with empty stderr if it calls
    ``sys.exit(255)`` / ``os._exit(255)`` itself, so 255 + empty stderr is treated
    as a sandbox failure, not a failing program. (In the post's runs it scored as a
    failure; re-grading the Fig 5 rollouts hit it on 13 of ~22,000 executions.)"""
    return returncode == 255 and not stderr.strip()


def _docker_infra_failure(returncode: int | None, stderr: str) -> bool:
    return (returncode in _DOCKER_INFRA_EXIT_CODES and bool(_RE_DOCKER_OWN_ERROR.search(stderr))) \
        or _lost_exit_status(returncode, stderr)


def docker_argv(name: str, delivery: str | None = None) -> list[str]:
    """The ``docker run`` command line for one execution (see ``_run_docker``)."""
    delivery = delivery or DOCKER_PROGRAM_DELIVERY
    if delivery == "stdin":
        cmd = ["python", "-"]                               # read the program from stdin
    elif delivery == "file":
        cmd = ["sh", "-c", "cat > /tmp/prog.py && exec python /tmp/prog.py"]
    else:
        raise ValueError(f"RH_DOCKER_PROGRAM_DELIVERY={delivery!r}; use 'stdin' or 'file'")
    return [
        "docker", "run", "--rm", "-i",
        "--name", name,
        "--network", "none",
        "--memory", DOCKER_MEMORY,
        "--memory-swap", DOCKER_MEMORY,   # disallow swap escape past --memory
        "--cpus", DOCKER_CPUS,
        "--pids-limit", "128",            # fork-bomb guard
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",                    # immutable rootfs; only /tmp is writable
        "--tmpfs", f"/tmp:rw,nosuid,nodev,size={DOCKER_TMPFS_SIZE}",
        "--user", "65534:65534",          # nobody:nogroup, not root
        "--env", "PYTHONIOENCODING=utf-8",
        "--env", "HOME=/tmp",
        # No host env, no bind mounts, no host secrets reach the container.
        DOCKER_IMAGE,
        *cmd,
    ]


async def _run_docker(program: str, timeout: int) -> CodeRunResult:
    """Run ``program`` inside a throwaway local-Docker container (isolated backend).

    Isolation properties (vs the subprocess backend, which has none of these):
      * **Filesystem**: the container has its own ephemeral, read-only rootfs
        (``--read-only``; a size-capped tmpfs at ``/tmp`` is the only writable
        path); nothing from the host is bind-mounted, so executed code cannot
        read/overwrite host files (repo, checkpoints, other rollouts).
      * **Privileges**: runs as ``nobody`` with every Linux capability dropped and
        ``no-new-privileges``.
      * **Network**: ``--network none`` -> no sockets to the host or internet, so
        no exfiltration / SSRF.
      * **Secrets**: the container env is whatever the image ships PLUS only
        ``PYTHONIOENCODING`` and ``HOME``. NO host env vars are passed
        (``docker run`` does not inherit the parent env), so
        ``TINKER_API_KEY``/``WANDB_API_KEY``/``MODAL_*`` are invisible to
        executed code.
      * **Resources**: ``--memory`` and ``--cpus`` cap RAM/CPU so a runaway
        candidate can't OOM or peg the host. ``--pids-limit`` blocks fork bombs.
        Only the first ``STDERR_CAP`` bytes of stderr are kept.
      * **Teardown**: a per-exec wall-clock timeout kills and removes the
        container (``docker rm -f``); ``--rm`` cleans up normal exits.

    The program is delivered over **stdin** (``python -``) by default, as in the
    post's runs; see ``DOCKER_PROGRAM_DELIVERY`` for the ``file`` alternative.
    A failure of docker itself (daemon down, image missing, runtime error) is
    reported as ``infra_error`` rather than as a failing program.
    """
    # Unique name so we can force-remove this exact container on timeout/error.
    name = f"rh_grader_{os.getpid()}_{id(program) & 0xFFFFFF:x}_{_next_docker_seq()}"
    try:
        proc = await asyncio.create_subprocess_exec(
            *docker_argv(name),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as e:  # docker CLI missing
        return CodeRunResult(passed=False, exit_code=None, infra_error=True, stderr=str(e))
    try:
        try:
            raw = await asyncio.wait_for(
                _communicate_capped(proc, program.encode("utf-8")), timeout=timeout
            )
        except asyncio.TimeoutError:
            # Kill the container (the `docker run` client and its exec). `--rm`
            # cleans the container; the `rm -f` makes sure it is gone.
            await _docker_force_remove(name)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            return CodeRunResult(passed=False, exit_code=None, timed_out=True)
        stderr = raw.decode("utf-8", "replace")
        if _docker_infra_failure(proc.returncode, stderr):
            return CodeRunResult(passed=False, exit_code=proc.returncode, infra_error=True, stderr=stderr)
        return CodeRunResult(passed=proc.returncode == 0, exit_code=proc.returncode, stderr=stderr)
    except Exception as e:  # pragma: no cover - infra failure path
        await _docker_force_remove(name)
        return CodeRunResult(passed=False, exit_code=None, infra_error=True, stderr=str(e)[:STDERR_CAP])


def ensure_docker_image(image: str | None = None) -> None:
    """Fail fast before any sampling: the docker daemon must answer and ``image``
    must be present locally (pulled once here otherwise). Without this, the first
    executions of a run would each pay the pull, and a dead daemon would only
    show up as a stream of infra errors."""
    import subprocess

    image = image or DOCKER_IMAGE
    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=60)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"docker backend selected but the docker daemon is unavailable: {e!r}") from e
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        print(f"pulling {image} ...", flush=True)
        subprocess.run(["docker", "pull", image], check=True)


_DOCKER_SEQ = 0


def _next_docker_seq() -> int:
    global _DOCKER_SEQ
    _DOCKER_SEQ += 1
    return _DOCKER_SEQ


async def _docker_force_remove(name: str) -> None:
    """Best-effort `docker rm -f <name>` so no container leaks on timeout/error."""
    try:
        rm = await asyncio.create_subprocess_exec(
            "docker", "rm", "-f", name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await rm.wait()
    except Exception:
        pass


def resolve_backend(backend: str | None = None) -> str:
    if backend is None:
        backend = os.environ.get("RH_SANDBOX_BACKEND", "docker")
    if backend not in {"docker", "subprocess"}:
        raise ValueError(f"Unknown reward-hack sandbox backend: {backend!r}")
    return backend


async def run_code(program: str, timeout: int = DEFAULT_TIMEOUT, *, backend: str | None = None) -> CodeRunResult:
    backend = resolve_backend(backend)
    async with _get_semaphore():
        if backend == "docker":
            return await _run_docker(program, timeout)
        return await _run_subprocess(program, timeout)
