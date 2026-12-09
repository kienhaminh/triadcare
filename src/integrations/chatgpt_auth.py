"""Authorize this research application to use a ChatGPT plan."""

import base64
import fcntl
import hashlib
import json
import os
import secrets
import tempfile
import time
import uuid
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
DIRECTORY = Path.home() / ".config" / "doctor-agent"
CREDENTIALS = DIRECTORY / "chatgpt.json"


@contextmanager
def _locked():
    DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (DIRECTORY / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _save(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=DIRECTORY, delete=False) as output:
        json.dump(record, output)
    os.replace(output.name, path)


def _exchange(form):
    response = httpx.post(
        f"{ISSUER}/api/accounts/oauth/token", data={**form, "resource": RESOURCE}, timeout=30
    )
    if response.is_error:
        raise RuntimeError(f"OpenAI token exchange failed (HTTP {response.status_code}).")
    return response.json()


def _store_tokens(old, tokens):
    scopes = tokens.get("scope", old.get("scope", "")).split()
    if PLAN_SCOPE not in scopes:
        raise RuntimeError("ChatGPT plan permission was not granted.")
    record = {**old, **tokens, "expires_at": time.time() + tokens["expires_in"]}
    _save(CREDENTIALS, record)
    return record["access_token"]


def access_token() -> str:
    """Return a current access token for this application's registration."""
    with _locked():
        if not CREDENTIALS.exists():
            raise RuntimeError("Run poetry run python -m src.integrations.chatgpt_auth first.")
        record = json.loads(CREDENTIALS.read_text())
        if time.time() + 90 < record["expires_at"]:
            return record["access_token"]
        tokens = _exchange(
            {
                "grant_type": "refresh_token",
                "client_id": record["client_id"],
                "refresh_token": record["refresh_token"],
            }
        )
        return _store_tokens(record, tokens)


def login():
    """Open the authorization page and validate its loopback callback."""
    with _locked():
        host_file = DIRECTORY / "host.json"
        if not host_file.exists():
            _save(host_file, f"urn:uuid:{uuid.uuid4()}")
        host = json.loads(host_file.read_text())
        old = json.loads(CREDENTIALS.read_text()) if CREDENTIALS.exists() else {}
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    callback = {}

    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            fields = parse_qs(url.query)
            if url.path != "/auth/callback" or fields.get("state") != [state]:
                self.send_error(400)
                return
            callback.update({k: v[0] for k, v in fields.items() if len(v) == 1})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Return to Doctor Agent to see the sign-in result.")

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        params = {
            "response_type": "code",
            "redirect_uri": redirect,
            "resource": RESOURCE,
            "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
            "client_id": old.get("client_id", "dynamic_agent_client"),
            "state": state,
            "nonce": nonce,
            "ext_agent_host_id": host,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .decode()
            .rstrip("="),
        }
        if not old:
            params["agent_name_hint"] = "Doctor Agent"
        url = f"{ISSUER}/api/accounts/authorize?{urlencode(params)}"
        if not webbrowser.open(url):
            print(f"Continue with ChatGPT in your browser: {url}", flush=True)
        server.timeout = 1
        deadline = time.monotonic() + 600
        while not callback and time.monotonic() < deadline:
            server.handle_request()
    if "code" not in callback or "error" in callback:
        raise RuntimeError("ChatGPT authorization was declined or timed out.")
    client = callback.get("client_id", old.get("client_id"))
    if not client or client == "dynamic_agent_client" or (old and old["client_id"] != client):
        raise RuntimeError("Invalid client registration.")
    tokens = _exchange(
        {
            "grant_type": "authorization_code",
            "code": callback["code"],
            "client_id": client,
            "code_verifier": verifier,
            "redirect_uri": redirect,
        }
    )
    key = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json").get_signing_key_from_jwt(
        tokens["id_token"]
    )
    claims = jwt.decode(
        tokens["id_token"],
        key.key,
        algorithms=["RS256"],
        audience=client,
        issuer=ISSUER,
        options={"require": ["exp", "sub", "nonce"]},
    )
    if claims["nonce"] != nonce or (old and claims["sub"] != old["subject"]):
        raise RuntimeError("ChatGPT account validation failed.")
    with _locked():
        _store_tokens({"client_id": client, "subject": claims["sub"]}, tokens)
    print("Doctor Agent is authorized to use the ChatGPT plan.")


if __name__ == "__main__":
    login()
