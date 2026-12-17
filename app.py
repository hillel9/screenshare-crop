#!/usr/bin/env python3
"""The web page for cropper.py. Start it with ./run.sh, then open http://localhost:8770

It listens on this computer only. Files you drop are saved under outputs/ and never leave the machine.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cropper

HERE = Path(__file__).parent
STATIC, SAMPLES, OUTPUTS = HERE / "static", HERE / "samples", HERE / "outputs"
PORT = int(os.environ.get("PORT", "8770"))
MAX_UPLOAD = 300 * 1024 * 1024
MODES = {"auto", "slide", "screenshare"}

jobs: dict[str, dict] = {}
one_at_a_time = threading.Lock()  # Florence-2 handles one file at a time


def work(job_id: str, source: Path, mode: str) -> None:
    job = jobs[job_id]

    def step(text: str) -> None:
        job["step"] = text

    if one_at_a_time.locked():
        step("Waiting for another file to finish")
    with one_at_a_time:
        try:
            job["result"] = cropper.process(source, OUTPUTS / job_id, mode, step)
            job["status"] = "done"
        except cropper.NotMedia as error:
            job.update(status="error", error=str(error))
        except Exception as error:  # shown on the page, so the person knows what went wrong
            job.update(status="error", error=f"Something went wrong: {error}")


def inside(folder: Path, name: str) -> Path | None:
    """The file `name` in `folder`, or None when the name points outside it or does not exist."""
    target = (folder / name).resolve()
    return target if target.is_file() and folder.resolve() in target.parents else None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if ranged and (ranged[1] or ranged[2]):  # the video player asks for parts of the file
            if ranged[1]:
                start, end = int(ranged[1]), min(int(ranged[2] or end), end)
            else:
                start = max(0, size - int(ranged[2]))
            if start > end:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = handle.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path.startswith("/api/job/"):
            job = jobs.get(path.removeprefix("/api/job/"))
            return self.send_json(job, 200) if job else self.send_json({"error": "No such job."}, 404)
        if path == "/api/samples":
            return self.send_json(sorted(p.name for p in SAMPLES.iterdir() if not p.name.startswith(".")))
        if path.startswith("/outputs/"):
            target = inside(OUTPUTS, path.removeprefix("/outputs/"))
        elif path.startswith("/samples/"):
            target = inside(SAMPLES, path.removeprefix("/samples/"))
        else:
            target = inside(STATIC, "index.html" if path == "/" else path.lstrip("/"))
        if target is None:
            return self.send_error(HTTPStatus.NOT_FOUND)
        self.send_file(target)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/api/crop":
            return self.send_error(HTTPStatus.NOT_FOUND)
        query = parse_qs(url.query)
        mode = query.get("mode", ["auto"])[0]
        if mode not in MODES:
            return self.send_json({"error": "Unknown mode."}, 400)

        job_id = uuid.uuid4().hex[:12]
        folder = OUTPUTS / job_id
        if "sample" in query:
            sample = inside(SAMPLES, query["sample"][0])
            if sample is None:
                return self.send_json({"error": "No such sample."}, 404)
            folder.mkdir(parents=True)
            source = folder / ("input" + sample.suffix.lower())
            shutil.copy(sample, source)
            name = sample.name
        else:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self.send_json({"error": "The file is empty."}, 400)
            if length > MAX_UPLOAD:
                return self.send_json({"error": "The file is larger than 300 MB."}, 413)
            name = Path(query.get("name", ["file"])[0]).name
            suffix = Path(name).suffix.lower()
            folder.mkdir(parents=True)
            source = folder / ("input" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ""))
            with source.open("wb") as handle:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(1 << 16, left))
                    if not chunk:
                        break
                    handle.write(chunk)
                    left -= len(chunk)

        jobs[job_id] = {"status": "working", "step": "Starting", "name": name, "input": source.name}
        threading.Thread(target=work, args=(job_id, source, mode), daemon=True).start()
        self.send_json({"job": job_id})


def main() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg is not installed. On a Mac: brew install ffmpeg. Elsewhere: https://ffmpeg.org")
    OUTPUTS.mkdir(exist_ok=True)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)  # this computer only
    except OSError:
        raise SystemExit(f"Port {PORT} is already in use. Start with another one: PORT=8771 ./run.sh")
    print(f"Open http://localhost:{PORT}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
