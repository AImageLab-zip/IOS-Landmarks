"""Tests for application/remote_jobs.py against a fake AutoBonding worker API.

Run from the repository root (only needs `requests`):
    python3 -m unittest discover -s tests -v
"""
import hashlib
import json
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from application.remote_jobs import FETCH_MARKER, JobFetcher  # noqa: E402

TOKEN = "worker-token"
JOB_ID = "8f2c4a5e-1111-4222-8333-944455556666"
FILES = {
    f"STEM_upper_{JOB_ID}.stl": b"upper scan bytes",
    f"STEM_lower_{JOB_ID}.stl": b"lower scan bytes",
    f"config_{JOB_ID}.json": b'{"ID": 7}',
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeWebsite:
    """Minimal /api/worker/ implementation, recording what the monitor did."""

    def __init__(self):
        self.files = dict(FILES)
        self.advertised = {name: sha(data) for name, data in FILES.items()}
        self.confirmed = []
        self.heartbeats = []
        self.list_status = 200
        website = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body=b"", ctype="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self):
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    self._send(401, b'{"error": "bad token"}')
                    return False
                return True

            def do_GET(self):
                if not self._authorized():
                    return
                if self.path.startswith("/api/worker/jobs/?"):
                    if website.list_status != 200:
                        return self._send(website.list_status, b"{}")
                    jobs = [{
                        "job_id": JOB_ID,
                        "files": [
                            {"name": n, "size": len(website.files[n]), "sha256": website.advertised[n]}
                            for n in website.files
                        ],
                    }] if not website.confirmed else []
                    return self._send(200, json.dumps({"jobs": jobs}).encode())
                prefix = f"/api/worker/jobs/{JOB_ID}/inputs/"
                if self.path.startswith(prefix):
                    name = self.path[len(prefix):]
                    if name in website.files:
                        return self._send(200, website.files[name], "application/octet-stream")
                return self._send(404, b"{}")

            def do_POST(self):
                if not self._authorized():
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == f"/api/worker/jobs/{JOB_ID}/fetched/":
                    expected = {n: sha(d) for n, d in website.files.items()}
                    if body.get("files") != expected:
                        return self._send(409, b'{"error": "mismatch"}')
                    website.confirmed.append(body["files"])
                    return self._send(200, b"{}")
                if self.path == "/api/worker/heartbeat/":
                    website.heartbeats.append(body)
                    return self._send(200, b"{}")
                return self._send(404, b"{}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class TestJobFetcher(unittest.TestCase):
    def setUp(self):
        self.website = FakeWebsite()
        self.addCleanup(self.website.stop)
        self.data_root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.data_root, ignore_errors=True)
        self.fetcher = JobFetcher(self.website.url, TOKEN, self.data_root, timeout=5)
        self.raw = self.data_root / JOB_ID / "raw_data"

    def test_fetches_verifies_and_confirms(self):
        self.assertEqual(self.fetcher.fetch_new(), 1)
        for name, data in FILES.items():
            self.assertEqual((self.raw / name).read_bytes(), data)
        self.assertTrue((self.raw / FETCH_MARKER).exists())
        self.assertFalse((self.data_root / JOB_ID / "raw_data.partial").exists())
        self.assertEqual(len(self.website.confirmed), 1)
        # Next poll: nothing new.
        self.assertEqual(self.fetcher.fetch_new(), 0)

    def test_corrupted_download_is_not_used(self):
        self.website.advertised[f"config_{JOB_ID}.json"] = "0" * 64
        self.assertEqual(self.fetcher.fetch_new(), 0)
        self.assertFalse(self.raw.exists())  # the monitor never sees a bad raw_data/
        self.assertEqual(self.website.confirmed, [])

    def test_foreign_raw_data_is_never_confirmed(self):
        self.raw.mkdir(parents=True)
        for name, data in FILES.items():
            (self.raw / name).write_bytes(data)
        self.assertEqual(self.fetcher.fetch_new(), 0)
        self.assertEqual(self.website.confirmed, [])

    def test_lost_confirmation_is_sent_again(self):
        self.raw.mkdir(parents=True)
        for name, data in FILES.items():
            (self.raw / name).write_bytes(data)
        (self.raw / FETCH_MARKER).write_text(json.dumps({n: sha(d) for n, d in FILES.items()}))
        self.assertEqual(self.fetcher.fetch_new(), 1)
        self.assertEqual(len(self.website.confirmed), 1)

    def test_website_down_does_not_raise(self):
        self.website.list_status = 503
        self.assertEqual(self.fetcher.fetch_new(), 0)
        self.website.stop()
        self.assertEqual(self.fetcher.fetch_new(), 0)

    def test_unsafe_names_are_rejected(self):
        self.website.files = {"../../etc/passwd": b"x"}
        self.website.advertised = {"../../etc/passwd": sha(b"x")}
        self.assertEqual(self.fetcher.fetch_new(), 0)
        self.assertFalse(self.raw.exists())

    def test_wrong_token_fails_cleanly(self):
        fetcher = JobFetcher(self.website.url, "wrong", self.data_root, timeout=5)
        self.assertEqual(fetcher.fetch_new(), 0)

    def test_heartbeat(self):
        self.fetcher.set_state("processing", JOB_ID)
        self.assertTrue(self.fetcher.send_heartbeat())
        beat = self.website.heartbeats[-1]
        self.assertTrue(beat["name"].startswith("monitor-prod@"))
        self.assertEqual(beat["info"]["state"], "processing")
        self.assertEqual(beat["info"]["job"], JOB_ID)

    def test_empty_token_is_refused(self):
        with self.assertRaises(ValueError):
            JobFetcher(self.website.url, "", self.data_root)


if __name__ == "__main__":
    unittest.main()
