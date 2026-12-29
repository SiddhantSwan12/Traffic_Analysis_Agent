"""The dashboard server: who may start a job, what they may start, and video ranges."""
import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard" / "backend"))
import jobs  # noqa: E402
import main  # noqa: E402

SOCKET = "ws://localhost:8000/ws/jobs"
DASHBOARD = {"origin": "http://localhost:3000"}


class FakeProcess:
    """Stands in for `python run.py ...`."""
    returncode = None

    def __init__(self, lines=(b"  track [####] 1/2\r  track [########] 2/2\n", b"done\n"), code=0, hang=False):
        self._lines, self._code, self._hang, self.terminated = lines, code, hang, False
        self.stdout = self._read()

    async def _read(self):
        for line in self._lines:
            yield line
        while self._hang and not self.terminated:
            await asyncio.sleep(0.01)

    async def wait(self):
        self.returncode = self._code
        return self._code

    def terminate(self):
        self.terminated = True
        self._code = -15


def no_results():
    raise FileNotFoundError("the tests have no analysed video")


@pytest.fixture
def started(monkeypatch):
    """Commands the server launched; set started.process to choose what each one does."""
    class Started(list):
        process = staticmethod(FakeProcess)

    calls = Started()

    async def launch(*command, **_):
        calls.append(command)
        calls.last = calls.process()
        return calls.last

    monkeypatch.setattr(jobs.asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(main, "RUNNER", jobs.JobRunner())
    monkeypatch.setattr(main.STORE, "load", no_results)
    return calls


@pytest.fixture
def client(started):
    with TestClient(main.app, base_url="http://localhost:8000") as c:
        yield c


def until(ws, kind):
    for _ in range(20):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost:3000.evil.example",
                                    "http://localhost:4000", "null"])
def test_other_websites_cannot_open_the_socket(client, started, origin):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(SOCKET, headers={"origin": origin}):
            pass
    assert started == []


def test_dashboard_can_run_a_named_job(client, started):
    with client.websocket_connect(SOCKET, headers=DASHBOARD) as ws:
        assert until(ws, "hello")["jobs"] == ["analytics", "preview"]
        ws.send_json({"type": "run", "job": "preview"})
        end = until(ws, "end")["job"]
    assert end["state"] == "done"
    assert end["lines"] == ["track [########] 2/2", "done"]      # only the last progress state
    assert started[0][2:] == ("run.py", *jobs.JOBS["preview"])


@pytest.mark.parametrize("message", [
    {"type": "run"},
    {"type": "run", "args": ["--model", "someone/else", "--outdir=/tmp/x"]},
    {"type": "run", "job": "--model"},
    {"type": "run", "job": ["preview", "--outdir", "/tmp/x"]},
    {"type": "run", "job": {"preview": 1}},
])
def test_arguments_are_never_accepted(client, started, message):
    with client.websocket_connect(SOCKET, headers=DASHBOARD) as ws:
        until(ws, "hello")
        ws.send_json(message)
        assert until(ws, "error")["message"] == "unknown job"
    assert started == []


def test_jobs_never_write_over_the_served_analysis():
    for args in jobs.JOBS.values():
        assert args.count("--outdir") == 1
        assert args[args.index("--outdir") + 1] == "output/_jobs"


def test_one_job_at_a_time_and_none_left_behind(started):
    started.process = lambda: FakeProcess(hang=True)
    with TestClient(main.app, base_url="http://localhost:8000") as c:
        with c.websocket_connect(SOCKET, headers=DASHBOARD) as ws:
            until(ws, "hello")
            ws.send_json({"type": "run", "job": "preview"})
            until(ws, "log")
            ws.send_json({"type": "run", "job": "analytics"})
            assert until(ws, "error")["message"] == "a job is already running"
    assert len(started) == 1
    assert started.last.terminated               # the server stopped it on shutdown


def test_a_job_that_cannot_start_is_reported_as_failed(client, started):
    def broken():
        raise FileNotFoundError("run.py")

    started.process = broken
    with client.websocket_connect(SOCKET, headers=DASHBOARD) as ws:
        until(ws, "hello")
        ws.send_json({"type": "run", "job": "preview"})
        assert until(ws, "end")["job"]["state"] == "failed"


def test_bad_messages_do_not_break_the_server(client):
    with client.websocket_connect(SOCKET, headers=DASHBOARD) as ws:
        until(ws, "hello")
        ws.send_json(["not", "an", "object"])
        ws.send_json({"type": "ping"})
        assert until(ws, "pong")
        ws.send_text("not json")
    assert client.get("/api/health").status_code == 200


def test_rebinding_a_foreign_name_to_localhost_is_refused(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/health").status_code == 200


@pytest.fixture
def video(client, monkeypatch, tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(bytes(range(100)))
    monkeypatch.setattr(main.STORE, "video_path", path)
    monkeypatch.setattr(main.STORE, "ready", True)
    monkeypatch.setattr(main.STORE, "error", None)
    return lambda r: client.get("/api/video", headers={"range": r} if r else {})


@pytest.mark.parametrize("header, first, last", [
    ("bytes=0-9", 0, 9), ("bytes=90-", 90, 99), ("bytes=-5", 95, 99), ("bytes=95-500", 95, 99), ("bytes=-500", 0, 99)])
def test_video_ranges(video, header, first, last):
    r = video(header)
    assert r.status_code == 206
    assert r.headers["content-range"] == f"bytes {first}-{last}/100"
    assert r.content == bytes(range(first, last + 1))


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=9-3", "bytes=-", "bytes=-0", "lines=1-2", "bytes=0-1,5-6"])
def test_impossible_ranges(video, header):
    r = video(header)
    assert r.status_code == 416
    assert r.headers["content-range"] == "bytes */100"


def test_whole_video(video):
    r = video(None)
    assert r.status_code == 200 and len(r.content) == 100
