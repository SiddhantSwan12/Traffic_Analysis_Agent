"""FastAPI backend for the traffic-insight dashboard.

Two transports, each where it belongs.

HTTP serves the video and all analysis data. The video goes out with byte-range
support so the browser can seek natively; overlay data goes out in fixed time
chunks so the browser can cache it, which makes scrubbing backwards free.

WebSocket serves only pipeline job progress -- the one thing here that is
genuinely server-push, because the client cannot know when a stage finishes.
"""
from __future__ import annotations

import json
import mimetypes
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jobs import JobRunner, allowed_origins, origin_allowed  # noqa: E402
from store import Store, IDX_MODE                 # noqa: E402

STORE = Store()


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.time()
    try:
        STORE.load()
        print(f"[store] ready in {time.time()-t0:.1f}s  "
              f"{STORE.n_chunks()} overlay chunks, "
              f"{len(STORE.net.gates)} approaches")
    except Exception as e:                        # keep the API up to report why
        STORE.error = f"{type(e).__name__}: {e}"
        print(f"[store] FAILED: {STORE.error}")
    yield
    await RUNNER.stop()


app = FastAPI(title="FlytBase Traffic Insight API", lifespan=lifespan)
# The API is meant for this machine only. Checking Host stops DNS rebinding, where
# a website points its own domain at 127.0.0.1 to get around the same-origin rule.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.add_middleware(
    CORSMiddleware, allow_origins=sorted(allowed_origins()), allow_methods=["GET"],
)


def _guard():
    if STORE.error:
        raise HTTPException(503, f"pipeline outputs not loaded - {STORE.error}")
    if not STORE.ready:
        raise HTTPException(503, "still loading")


# ----------------------------------------------------------------------- meta
@app.get("/api/health")
def health():
    return {"ready": STORE.ready, "error": STORE.error}


@app.get("/api/meta")
def meta():
    _guard()
    m = STORE.meta()
    return {**m.__dict__, "modes": IDX_MODE,
            "n_chunks": STORE.n_chunks(),
            "totals": STORE.insights.get("totals", {})}


# ---------------------------------------------------------------------- video
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


@app.get("/api/video")
def video(request: Request):
    """Byte-range video streaming.

    Implemented explicitly rather than with FileResponse because seeking in a
    large mp4 depends on 206 Partial Content; without it the browser downloads
    768 MB before it will let anyone scrub.
    """
    _guard()
    path: Path = STORE.video_path
    if not path.exists():
        raise HTTPException(404, "video not found")
    size = path.stat().st_size
    ctype = mimetypes.guess_type(str(path))[0] or "video/mp4"

    rng = request.headers.get("range")
    if not rng:
        return StreamingResponse(
            _read(path, 0, size - 1), media_type=ctype,
            headers={"Content-Length": str(size), "Accept-Ranges": "bytes"})

    unsatisfiable = HTTPException(416, "range not satisfiable",
                                  headers={"Content-Range": f"bytes */{size}"})
    m = RANGE_RE.fullmatch(rng.strip())
    if not m or not any(m.groups()):
        raise unsatisfiable
    first, last = m.groups()
    if not first:                                  # "bytes=-500": the last 500 bytes
        start, end = max(size - int(last), 0), size - 1
    else:
        start = int(first)
        end = int(last) if last else start + 4 * 1024 * 1024 - 1
    end = min(end, size - 1)
    if start > end:
        raise unsatisfiable
    return StreamingResponse(
        _read(path, start, end), status_code=206, media_type=ctype,
        headers={"Content-Range": f"bytes {start}-{end}/{size}",
                 "Accept-Ranges": "bytes",
                 "Content-Length": str(end - start + 1)})


def _read(path: Path, start: int, end: int, block: int = 512 * 1024):
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start + 1
        while left > 0:
            data = f.read(min(block, left))
            if not data:
                break
            left -= len(data)
            yield data


# -------------------------------------------------------------------- overlay
@app.get("/api/chunk/{idx}")
def chunk(idx: int):
    """Overlay boxes for one time chunk.

    Immutable once computed, so it is marked cacheable for a year; the browser
    then re-renders a rewatched segment with no network at all.
    """
    _guard()
    return Response(
        content=json.dumps(STORE.chunk(idx), separators=(",", ":")),
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/api/track/{display_id}")
def track(display_id: int):
    _guard()
    d = STORE.track_detail(display_id)
    if not d:
        raise HTTPException(404, "no such track")
    return d


# ------------------------------------------------------------------- insights
@app.get("/api/insights")
def insights():
    _guard()
    return JSONResponse(STORE.insights)


@app.get("/api/insights/{key}")
def insight(key: str):
    _guard()
    if key not in STORE.insights:
        raise HTTPException(404, f"unknown insight '{key}'")
    return JSONResponse({key: STORE.insights[key]})


@app.get("/api/reasoning")
def reasoning():
    _guard()
    return JSONResponse(STORE.reasoning)


@app.get("/api/flow")
def flow_all():
    _guard()
    # the time-space payload is large; this returns everything BUT it
    return JSONResponse({k: v for k, v in STORE.flow.items() if k != "time_space"})


@app.get("/api/flow/timespace/{corridor}")
def timespace(corridor: str):
    _guard()
    ts = STORE.flow.get("time_space", {}).get(corridor)
    if ts is None:
        raise HTTPException(404, f"no corridor '{corridor}'")
    return Response(content=json.dumps(ts, separators=(",", ":")),
                    media_type="application/json",
                    headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/api/map/{kind}")
def geojson(kind: str):
    _guard()
    if kind not in ("approaches", "desire_lines", "queues", "trajectories"):
        raise HTTPException(404, "unknown layer")
    return JSONResponse(STORE.geojson(kind))


# ------------------------------------------------------------------ websocket
RUNNER = JobRunner()


@app.websocket("/ws/jobs")
async def ws_jobs(ws: WebSocket):
    if not origin_allowed(ws):
        await ws.close(code=1008)          # refused before the handshake completes
        return
    await RUNNER.join(ws)
    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type") if isinstance(msg, dict) else None
            if kind == "run":
                error = RUNNER.start(msg.get("job"))
                if error:
                    await ws.send_json({"type": "error", "message": error})
            elif kind == "ping":
                await ws.send_json({"type": "pong"})
    except (WebSocketDisconnect, ValueError):    # ValueError: the message was not JSON
        pass
    finally:
        RUNNER.leave(ws)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
