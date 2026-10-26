"""Loopback-only foreground annotation reviewer. No group/rank files are served."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
DECISIONS = ("CORRECT", "CONFIRMED_ERROR", "MODEL_ERROR", "AMBIGUOUS", "INSUFFICIENT_CONTEXT",
             "ANNOTATION_POLICY_UNCERTAIN")
FIELDS = ("sample_id", "blind_id", "review_decision", "corrected_labels", "notes", "reviewer", "updated_utc", "revision")
PUBLIC_KEYS = ("presentation_index", "blind_id", "sample_id", "video", "frame", "timestamp_seconds", "session_id",
               "chimp_id", "original_labels", "original_native_indices", "context_asset", "excerpt_asset",
               "excerpt_start_seconds", "excerpt_center_seconds", "excerpt_duration_seconds", "source_video_path")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


class ReviewStore:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.manifest = read_csv(self.root / "blinded_review_manifest.csv")
        self.samples = {r["sample_id"]: r for r in self.manifest}
        if len(self.samples) != len(self.manifest):
            raise ValueError("Duplicate stable sample IDs")
        self.classes = json.loads((self.root / "public_classes.json").read_text())
        self.lock = threading.Lock()

    def load(self):
        rows = read_csv(self.root / "review_decisions.csv")
        if len(rows) != len(self.samples) or {r['sample_id'] for r in rows} != set(self.samples):
            raise ValueError("Decision file no longer matches manifest")
        for row in rows:
            if row['blind_id'] != self.samples[row['sample_id']]['blind_id'] or int(row['revision']) < 0 or \
                    row['review_decision'] not in ('', *DECISIONS):
                raise ValueError("Decision identity/revision/category is corrupted; restore a backup")
        return rows

    def save(self, payload):
        sid = payload.get("sample_id")
        if sid not in self.samples or payload.get("blind_id") != self.samples[sid]["blind_id"]:
            raise ValueError("Unknown stable sample ID")
        decision = payload.get("review_decision")
        if decision not in DECISIONS:
            raise ValueError("Choose an allowed human review decision")
        if not isinstance(payload.get('reviewer'), str):
            raise ValueError("Reviewer must be a name or reviewer ID")
        reviewer, notes = payload.get("reviewer", "").strip(), payload.get("notes", "")
        if not reviewer or len(reviewer) > 100 or not isinstance(notes, str) or len(notes) > 10000:
            raise ValueError("Reviewer is required; reviewer/notes length invalid")
        corrected = payload.get("corrected_labels")
        if corrected is not None and (not isinstance(corrected, list) or len(set(corrected)) != len(corrected) or
                                      any(x not in self.classes for x in corrected)):
            raise ValueError("Corrected labels must use the native class names")
        if decision == "CONFIRMED_ERROR" and corrected is None:
            raise ValueError("Confirmed error requires corrected labels, including an explicit empty list if applicable")
        if decision == "ANNOTATION_POLICY_UNCERTAIN":
            if not notes.strip():
                raise ValueError("Policy uncertainty requires notes explaining the unresolved annotation rule")
            if corrected is not None:
                raise ValueError("Policy uncertainty must leave corrected labels unset; record alternatives in notes")
        if decision in ("CORRECT", "MODEL_ERROR") and corrected is not None:
            given = json.loads(self.samples[sid]["original_labels"])
            if set(corrected) != set(given):
                raise ValueError("A correct/model-error decision cannot simultaneously change the given labels")
        with self.lock:
            rows = self.load()
            row = next(r for r in rows if r["sample_id"] == sid)
            if int(payload.get("expected_revision", -1)) != int(row["revision"]):
                raise RuntimeError("This decision changed in another tab. Reload before saving.")
            before = dict(row)
            row.update(review_decision=decision,
                       corrected_labels="" if corrected is None else json.dumps(corrected, ensure_ascii=False),
                       notes=notes, reviewer=reviewer, updated_utc=datetime.now(timezone.utc).isoformat(),
                       revision=str(int(row["revision"])+1))
            backup = self.root / "decision_backups"
            backup.mkdir(exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + secrets.token_hex(4)
            original = (self.root / "review_decisions.csv").read_bytes()
            with (backup / (stamp+".csv")).open("xb") as stream:
                stream.write(original)
            temp = self.root / (".review_decisions_"+secrets.token_hex(8)+".tmp")
            with temp.open("xb") as stream:
                stream.write(csv_bytes(rows))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.root / "review_decisions.csv")
            with (self.root / "decision_history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(previous=before, saved=row), ensure_ascii=False)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            return dict(row)


def make_server(root=ROOT, port=8765):
    store = ReviewStore(root)
    token = secrets.token_urlsafe(32)
    static = {"/": "interface/index.html", "/app.js": "interface/app.js", "/styles.css": "interface/styles.css"}
    assets = {"/"+r[key]: store.root / r[key] for r in store.manifest for key in ("context_asset", "excerpt_asset")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print("[local review] " + fmt % args, flush=True)

        def reply(self, data, content_type="application/json", code=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/api/bootstrap":
                samples = [{k: r[k] for k in PUBLIC_KEYS} for r in store.manifest]
                self.reply(dict(samples=samples, classes=store.classes, decisions=store.load(), csrf_token=token))
            elif path == "/api/export.csv":
                self.reply(csv_bytes(store.load()), "text/csv; charset=utf-8")
            elif path in static:
                file = store.root / static[path]
                self.reply(file.read_bytes(), mimetypes.guess_type(str(file))[0]+"; charset=utf-8")
            elif path in assets:
                file = assets[path].resolve()
                if not file.is_relative_to(store.root / "assets"):
                    self.reply(dict(error="Forbidden"), code=403)
                    return
                size = file.stat().st_size
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                start, end = (int(match[1]), min(size-1, int(match[2]) if match[2] else size-1)) if match else (0, size-1)
                if start > end or start >= size:
                    self.reply(dict(error="Invalid byte range"), code=416)
                    return
                self.send_response(206 if match else 200)
                self.send_header("Content-Type", mimetypes.guess_type(str(file))[0])
                self.send_header("Content-Length", str(end-start+1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("X-Content-Type-Options", "nosniff")
                if match:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                try:
                    with file.open("rb") as stream:
                        stream.seek(start)
                        remaining = end-start+1
                        while remaining:
                            part = stream.read(min(1024*1024, remaining))
                            if not part:
                                break
                            self.wfile.write(part)
                            remaining -= len(part)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                # Mapping, reports, provenance, raw files, directory listings and
                # path traversal are NEVER accessible via this allowlist server.
                self.reply(dict(error="Not found"), code=404)

        def do_POST(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}") or \
                    (origin is not None and origin != "http://"+host) or self.headers.get("X-Review-Token") != token:
                self.reply(dict(error="Local session token/origin required"), code=403)
                return
            if urlsplit(self.path).path != "/api/decision":
                self.reply(dict(error="Not found"), code=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 40000:
                    raise ValueError("Invalid payload size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a decision object")
                self.reply(dict(saved=store.save(payload)))
            except RuntimeError as error:
                self.reply(dict(error=str(error)), code=409)
            except (ValueError, TypeError, KeyError) as error:
                self.reply(dict(error=str(error)), code=400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.review_store = store
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = make_server(port=args.port)
    print(f"Blinded review interface: http://127.0.0.1:{server.server_port}/\n"
          f"Foreground server; Ctrl+C to stop. Decisions persist in {ROOT / 'review_decisions.csv'}\n"
          "No cloud services, outcome calculation, or unblinding endpoints.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped. Saved decisions remain on disk.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
