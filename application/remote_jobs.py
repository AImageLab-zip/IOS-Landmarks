"""Pull new jobs from the AutoBonding website (split deployment).

The website and this GPU monitor may run on different machines. Instead of the
website writing the scans into this machine's data folder, the monitor asks for
them through the website's worker API (all calls send "Authorization: Bearer
<API_TOKEN>", the website's WORKER_API_TOKEN):

    GET  {api}/api/worker/jobs/?debug=0|1            jobs whose scans are ready
    GET  {api}/api/worker/jobs/<id>/inputs/<name>    one input file
    POST {api}/api/worker/jobs/<id>/fetched/         {"files": {name: sha256}}
    POST {api}/api/worker/heartbeat/                 shown on the website dashboard

Each job lands in <data_root>/<job_id>/raw_data/ exactly as in the single-machine
setup (written to raw_data.partial/ first and renamed once complete and verified),
so the rest of the monitor does not change. The outputs stay on this machine.
"""
import hashlib
import json
import os
import re
import shutil
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

# Written into raw_data/ by this module: only such folders may be confirmed to the
# website, which then deletes its own copy of the scans.
FETCH_MARKER = ".fetched_from_api"

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _SAFE_NAME.match(name):
        raise ValueError(f"unsafe name from the website: {name!r}")
    return name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class JobFetcher:
    def __init__(
        self,
        api_url: str,
        token: str,
        data_root: Path,
        debug: bool = False,
        timeout: float = 60,
        heartbeat_every: float = 30,
        name: str | None = None,
    ):
        if not token:
            raise ValueError("API_TOKEN is empty: the website's worker API needs its token")
        self.api_url = api_url.rstrip("/")
        self.data_root = Path(data_root)
        self.debug = debug
        self.timeout = timeout
        self.heartbeat_every = heartbeat_every
        self.lane = "debug" if debug else "prod"
        # A stable label (WORKER_HOST, e.g. "pdor"): inside Docker the hostname is the
        # container id, which changes on every rebuild and would leave stale rows on
        # the dashboard.
        self.host = os.getenv("WORKER_HOST") or socket.gethostname()
        self.name = name or f"monitor-{self.lane}@{self.host}"
        self._token = token
        self.session = self._new_session()
        self.state = {"state": "starting", "since": datetime.now().isoformat()}
        self._heartbeat_thread = None

    def _new_session(self) -> requests.Session:
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {self._token}"
        return session

    # ------------------------------------------------------------------
    # Fetching inputs
    # ------------------------------------------------------------------

    def fetch_new(self) -> int:
        """Download every job whose scans are ready. Returns how many were confirmed.

        Network or file errors are printed and retried on the next call: they never
        stop the monitor.
        """
        try:
            resp = self.session.get(
                f"{self.api_url}/api/worker/jobs/",
                params={"debug": int(self.debug)}, timeout=self.timeout,
            )
            resp.raise_for_status()
            jobs = resp.json().get("jobs", [])
        except (requests.RequestException, ValueError) as e:
            print(f"⚠️  Cannot list new jobs from {self.api_url}: {e}")
            return 0

        confirmed = 0
        for job in jobs:
            try:
                if self._fetch_job(job):
                    confirmed += 1
            except (requests.RequestException, OSError, ValueError, KeyError) as e:
                print(f"⚠️  Fetching job {job.get('job_id')} failed, will retry: {e}")
        return confirmed

    def _fetch_job(self, job: dict) -> bool:
        job_id = _check_name(job["job_id"])
        job_dir = self.data_root / job_id
        raw_dir = job_dir / "raw_data"

        if raw_dir.is_dir():
            if not (raw_dir / FETCH_MARKER).exists():
                # raw_data/ was written by someone else (e.g. a website sharing this
                # folder). Never confirm it: the website would delete its only copy.
                print(f"⚠️  {job_id}: raw_data/ exists but was not fetched from the API; not confirming")
                return False
            # Fetched earlier but the confirmation was lost: confirm again.
            hashes = json.loads((raw_dir / FETCH_MARKER).read_text())
        else:
            hashes = self._download_inputs(job_id, job["files"], job_dir)
            print(f"📥 {job_id}: fetched {len(hashes)} input file(s)")

        resp = self.session.post(
            f"{self.api_url}/api/worker/jobs/{job_id}/fetched/",
            json={"files": hashes}, timeout=self.timeout,
        )
        if resp.status_code == 409:
            print(f"⚠️  {job_id}: the website reports a file mismatch: {resp.text[:300]}")
            return False
        resp.raise_for_status()
        return True

    def _download_inputs(self, job_id: str, files: list[dict], job_dir: Path) -> dict[str, str]:
        partial = job_dir / "raw_data.partial"
        if partial.exists():
            shutil.rmtree(partial)  # left by an interrupted attempt
        partial.mkdir(parents=True)

        hashes = {}
        for entry in files:
            name = _check_name(entry["name"])
            dest = partial / name
            url = f"{self.api_url}/api/worker/jobs/{job_id}/inputs/{name}"
            with self.session.get(url, stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as out:
                    for chunk in resp.iter_content(1024 * 1024):
                        out.write(chunk)
            digest = _sha256(dest)
            if digest != entry["sha256"] or dest.stat().st_size != entry["size"]:
                raise ValueError(f"{name}: checksum or size does not match the website's")
            hashes[name] = digest

        # The marker goes in before the rename, so a complete raw_data/ always has it.
        (partial / FETCH_MARKER).write_text(json.dumps(hashes))
        partial.rename(job_dir / "raw_data")
        return hashes

    # ------------------------------------------------------------------
    # Heartbeat (background thread: keeps beating during long jobs)
    # ------------------------------------------------------------------

    def set_state(self, state: str, job_id: str | None = None):
        self.state = {"state": state, "since": datetime.now().isoformat()}
        if job_id:
            self.state["job"] = job_id

    def start_heartbeat(self):
        if self._heartbeat_thread is None:
            self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeat_thread.start()

    def _heartbeat_loop(self):
        session = self._new_session()  # requests sessions are not shared across threads
        while True:
            self.send_heartbeat(session)
            time.sleep(self.heartbeat_every)

    def send_heartbeat(self, session: requests.Session | None = None) -> bool:
        info = {
            "host": self.host,
            "role": "GPU monitor",
            "lane": self.lane,
            "data_root": str(self.data_root),
            **self.state,
        }
        try:
            (session or self.session).post(
                f"{self.api_url}/api/worker/heartbeat/",
                json={"name": self.name, "info": info}, timeout=10,
            ).raise_for_status()
            return True
        except requests.RequestException as e:
            print(f"⚠️  Heartbeat to {self.api_url} failed: {e}")
            return False
