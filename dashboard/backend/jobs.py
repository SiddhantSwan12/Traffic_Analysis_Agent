"""Pipeline jobs the dashboard may start, and who may start them.

The socket used to accept raw command line arguments from any page. Browsers let
every website open a WebSocket to localhost, so any page the user happened to
visit could have run `run.py --model someone/repo`, and loading a PyTorch
checkpoint can execute code. So now:

* a client names a job from JOBS and cannot supply arguments;
* the handshake is refused unless it comes from the dashboard's own origin.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

from fastapi import WebSocket

ROOT = Path(__file__).resolve().parents[2]
VIDEO = "Dataset_Video/Intersection_1080p.MP4"

# A dashboard button must never overwrite the analysis the dashboard is serving:
# a 20-second preview writes the same file names as a full run.
JOB_OUTDIR = "output/_jobs"
COMMON = ("--video", VIDEO, "--no-render", "--outdir", JOB_OUTDIR)

JOBS: dict[str, tuple[str, ...]] = {
    "preview": (*COMMON, "--preview", "20"),
    "analytics": (*COMMON, "--from-tracks"),
}

MAX_LINES = 400


def allowed_origins() -> set[str]:
    configured = os.environ.get("DASHBOARD_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return {o.strip().rstrip("/") for o in configured.split(",") if o.strip()}


def origin_allowed(ws: WebSocket) -> bool:
    # Browsers always send Origin and scripts on a page cannot change it. Tools
    # outside a browser send none; they already run on this machine.
    origin = ws.headers.get("origin")
    return origin is None or origin.rstrip("/") in allowed_origins()


class JobRunner:
    """Runs one job at a time and pushes its output to every connected client."""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.current: dict | None = None
        self._task: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None

    async def join(self, ws: WebSocket):
        await ws.accept()
        self.clients.add(ws)
        await ws.send_json({"type": "hello", "job": self.current, "jobs": sorted(JOBS)})

    def leave(self, ws: WebSocket):
        self.clients.discard(ws)

    async def broadcast(self, msg: dict):
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:
                self.leave(ws)

    def start(self, name) -> str | None:
        """Start a job. Returns an error message, or None when it started."""
        if not isinstance(name, str) or name not in JOBS:
            return "unknown job"
        if self.current and self.current["state"] == "running":
            return "a job is already running"
        self.current = {"job": name, "state": "running", "started": time.time(), "lines": []}
        # The event loop keeps only a weak reference to a task, so hold on to it.
        self._task = asyncio.create_task(self._run(JOBS[name]))
        return None

    async def _run(self, args: tuple[str, ...]):
        job = self.current
        await self.broadcast({"type": "start", "job": job})
        code: int | None = None
        try:
            self._proc = await asyncio.create_subprocess_exec(
                sys.executable, "-u", "run.py", *args, cwd=str(ROOT),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            async for raw in self._proc.stdout:
                # progress bars redraw one line with \r; keep the latest state
                line = raw.decode(errors="ignore").rstrip().rsplit("\r", 1)[-1].strip()
                if not line or "deprecated" in line:
                    continue
                job["lines"] = [*job["lines"][-(MAX_LINES - 1):], line]
                await self.broadcast({"type": "log", "line": line})
            code = await self._proc.wait()
        except Exception as e:
            await self.broadcast({"type": "error", "message": f"job stopped: {type(e).__name__}"})
        finally:
            job["state"] = "done" if code == 0 else "failed"
            job["returncode"] = code
            self._proc = None
        await self.broadcast({"type": "end", "job": job})

    async def stop(self):
        """Do not leave a pipeline running after the server has gone."""
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
        if self._task and not self._task.done():
            await asyncio.wait([self._task], timeout=5)
