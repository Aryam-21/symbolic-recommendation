"""Authenticated batch bridge: Mindplex hydration -> PeTTaChainer scoring."""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import signal
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..integrations.mindplex import MindplexScorer

MAX_USERS = 20
MAX_REQUEST_BYTES = 4096
MAX_BACKEND_BYTES = 4 * 1024 * 1024


def _backend_url(value):
    if not isinstance(value, str) or value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("invalid Mindplex backend URL")
    parsed = urlsplit(value)
    try:
        parsed.port
    except ValueError as error:
        raise ValueError("invalid Mindplex backend URL") from error
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("invalid Mindplex backend URL")
    try:
        local = ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        local = parsed.hostname.lower() == "localhost"
    if parsed.scheme != "https" and not local:
        raise ValueError("non-loopback Mindplex URLs must use HTTPS")
    return value.rstrip("/")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_hydration(base_url, token, user_id, *, timeout=30):
    body = json.dumps({"userId": user_id, "limit": 40}).encode()
    request = Request(_backend_url(base_url) + "/internal/symbolic-recommendation/input",
                      data=body, method="POST", headers={"Content-Type": "application/json",
                      "Authorization": f"Bearer {token}"})
    try:
        with build_opener(_NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read(MAX_BACKEND_BYTES + 1)
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError("Mindplex hydration request failed") from error
    if len(raw) > MAX_BACKEND_BYTES:
        raise ValueError("Mindplex hydration response exceeds limit")
    try:
        payload = json.loads(raw)
        return payload["data"]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("invalid Mindplex hydration response") from error


def fetch_active_library(base_url, token, *, timeout=30):
    """Read the backend's atomically bound descriptor and exact source rows."""
    from ..integrations.rule_hash import source_facts_hash
    request = Request(_backend_url(base_url) + "/internal/symbolic-recommendation/rules/active",
                      headers={"Authorization": f"Bearer {token}"})
    try:
        with build_opener(_NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read(MAX_BACKEND_BYTES + 1)
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError("Mindplex active rule read failed") from error
    if len(raw) > MAX_BACKEND_BYTES:
        raise ValueError("Mindplex active rule response exceeds limit")
    try:
        value = json.loads(raw)["data"]
        descriptor, rows = value["descriptor"], value["rows"]
        if (not isinstance(descriptor, dict) or descriptor.get("status") != "ready"
                or descriptor.get("namespace") != "rules:global" or not isinstance(rows, list)
                or descriptor.get("rule_count") != len(rows)
                or source_facts_hash(rows, version=descriptor.get("version"), count=len(rows)) != descriptor.get("source_facts_hash")):
            raise ValueError("invalid active rule binding")
        return descriptor
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid Mindplex active rule response") from error


class ActiveModelScorer:
    """Pin a verified immutable artifact for one batch; never serve stale fallback."""
    def __init__(self, catalog, owner, backend_url, backend_token):
        self.catalog, self.owner = catalog, owner
        self.backend_url, self.backend_token = backend_url, backend_token
        self.descriptor = self.scorer = None

    @contextmanager
    def pin(self):
        descriptor = fetch_active_library(self.backend_url, self.backend_token)
        if descriptor != self.descriptor:
            saved = self.catalog.get(owner=self.owner, artifact_id=descriptor.get("artifact_id"))
            if saved is None or saved[0] != descriptor:
                raise ValueError("active artifact is unavailable or mismatched")
            replacement = MindplexScorer(saved[1])
            if (replacement.lab.version != descriptor["version"]
                    or replacement.lab._serving_model_sha256 != saved[1].get("model_sha256")):
                replacement.close()
                raise ValueError("active model version or digest mismatch")
            old = self.scorer
            self.scorer, self.descriptor = replacement, descriptor
            if old is not None:
                old.close()
        yield self
        if fetch_active_library(self.backend_url, self.backend_token) != descriptor:
            raise RuntimeError("active rule library changed during batch")

    def score(self, payload):
        result = self.scorer.score(payload)
        result["snapshot"]["ruleLibrary"] = {key:self.descriptor[key] for key in
            ("namespace", "version", "artifact_id", "sha256", "source_facts_hash")}
        return result

    def close(self):
        if self.scorer is not None:
            self.scorer.close()


def _validate_users(user_ids):
    if (not isinstance(user_ids, list) or not 1 <= len(user_ids) <= MAX_USERS
            or any(type(user_id) is not int or not 1 <= user_id <= 2**53 - 1 for user_id in user_ids)
            or len(set(user_ids)) != len(user_ids)):
        raise ValueError("userIds must contain 1-20 unique positive integer IDs")


def score_users(scorer, base_url, backend_token, user_ids):
    _validate_users(user_ids)
    results = []
    for user_id in user_ids:
        try:
            hydration = fetch_hydration(base_url, backend_token, user_id)
            if hydration.get("userId") != user_id:
                raise ValueError("backend returned a different user")
            results.append({"userId": user_id, "result": scorer.score(hydration), "error": None})
        except Exception as error:
            results.append({"userId": user_id, "result": None, "error": type(error).__name__})
    return results


def handler_for(scorer, base_url, backend_token, worker_token):
    gate = threading.BoundedSemaphore(1)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def log_message(self, *_args):
            pass

        def send_json(self, status, data):
            content = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            self.send_json(200 if self.path == "/health" else 404,
                           {"status": "ready"} if self.path == "/health" else {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/batch":
                return self.send_json(404, {"error": "not found"})
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode("utf-8"), f"Bearer {worker_token}".encode("utf-8")):
                return self.send_json(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", ""))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or set(body) != {"userIds"}:
                    raise ValueError
                _validate_users(body["userIds"])
            except (ValueError, TypeError, UnicodeDecodeError):
                return self.send_json(400, {"error": "invalid request"})
            if not gate.acquire(blocking=False):
                return self.send_json(503, {"error": "scorer busy"})
            try:
                try:
                    with scorer.pin() as pinned:
                        results = score_users(pinned, base_url, backend_token, body["userIds"])
                except Exception:
                    return self.send_json(503, {"error": "active rule library unavailable or changed"})
                self.send_json(200, {"results": results})
            finally:
                gate.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7071)
    args = parser.parse_args()
    backend_token = os.environ.get("MINDPLEX_API_TOKEN", "")
    worker_token = os.environ.get("SYMBOLIC_SCORER_TOKEN", "")
    dsn, owner = os.environ.get("SCORER_DATABASE_URL", ""), os.environ.get("SCORER_SERVICE_OWNER", "")
    if (not backend_token or len(worker_token.encode("utf-8")) < 32
            or not dsn or not owner or any(c in backend_token + worker_token for c in "\r\n") or not 1 <= args.port <= 65535):
        parser.error("MINDPLEX_API_TOKEN, SYMBOLIC_SCORER_TOKEN, SCORER_DATABASE_URL and SCORER_SERVICE_OWNER are required")
    _backend_url(args.backend_url)
    from ..integrations.rule_artifacts import RuleArtifacts
    scorer = ActiveModelScorer(RuleArtifacts(dsn), owner, args.backend_url, backend_token)
    server = ThreadingHTTPServer((args.host, args.port),
                                 handler_for(scorer, args.backend_url, backend_token, worker_token))
    def stop(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        server.serve_forever()
    finally:
        server.server_close()
        scorer.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
