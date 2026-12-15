"""Claude subscription login and direct Messages API transport for the judge."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import secrets
import subprocess
import tempfile
import time
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode

import httpx

from src.evaluation.judge import Judge, JudgeError
from src.evaluation.judge_usage import record_usage

CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
TOKEN_URL = "https://console.anthropic.com/v1/oauth/token"
REDIRECT_URI = "https://console.anthropic.com/oauth/code/callback"
CREDENTIAL_DIR = Path.home() / ".config" / "medical-agent" / "claude-judge"
TOKEN_FILE = CREDENTIAL_DIR / "oauth.json"


def _strip_code_fence(text: str) -> str:
    """Remove a Markdown code fence that the judge can put around its JSON answer."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        return text[3:-3].removeprefix("json")
    return text


@contextmanager
def credential_lock():
    CREDENTIAL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(CREDENTIAL_DIR, 0o700)
    with (CREDENTIAL_DIR / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def save_tokens(tokens: dict) -> None:
    data = {**tokens, "expires_at": time.time() + tokens["expires_in"]}
    fd, path = tempfile.mkstemp(dir=CREDENTIAL_DIR, prefix="oauth-")
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(data, file)
        os.replace(path, TOKEN_FILE)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def exchange(body: dict) -> dict:
    try:
        response = httpx.post(TOKEN_URL, json=body, timeout=30)
        response.raise_for_status()
        tokens = response.json()
        if not all(key in tokens for key in ("access_token", "refresh_token", "expires_in")):
            raise ValueError("Token response is incomplete")
        return tokens
    except (httpx.HTTPError, ValueError) as error:
        raise JudgeError(f"Claude OAuth failed: {error}") from error


def login() -> None:
    verifier = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    params = {
        "code": "true", "client_id": CLIENT_ID, "response_type": "code",
        "redirect_uri": REDIRECT_URI, "scope": "org:create_api_key user:profile user:inference",
        "code_challenge": challenge.decode().rstrip("="), "code_challenge_method": "S256",
        "state": verifier,
    }
    url = "https://claude.ai/oauth/authorize?" + urlencode(params)
    print(f"Open this link to authorize Claude:\n{url}")
    webbrowser.open(url)
    raw = input("Paste the authorization code: ").strip()
    code, separator, state = raw.partition("#")
    if not code or (separator and state != verifier):
        raise JudgeError("Invalid authorization code or state.")
    with credential_lock():
        save_tokens(exchange({
            "grant_type": "authorization_code", "client_id": CLIENT_ID, "code": code,
            "state": verifier, "redirect_uri": REDIRECT_URI, "code_verifier": verifier,
        }))
    print(f"Claude credentials saved to {TOKEN_FILE}.")


def access_token() -> str:
    if os.environ.get("CLAUDE_JUDGE_AUTH_SOURCE") == "claude-code":
        try:
            result = subprocess.run(
                ["security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],
                capture_output=True, text=True, check=True, timeout=30,
            )
            oauth = json.loads(result.stdout)["claudeAiOauth"]
            if oauth["expiresAt"] <= time.time() * 1000 + 60000:
                raise ValueError("Claude Code access token has expired")
            return oauth["accessToken"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
            raise JudgeError(
                "Cannot read a valid Claude Code login from macOS Keychain. "
                "Refresh the login in Claude Code or use the judge's OAuth login."
            ) from error
    with credential_lock():
        try:
            tokens = json.loads(TOKEN_FILE.read_text())
            if tokens["expires_at"] <= time.time() + 60:
                tokens = exchange({
                    "grant_type": "refresh_token", "client_id": CLIENT_ID,
                    "refresh_token": tokens["refresh_token"],
                })
                save_tokens(tokens)
            return tokens["access_token"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise JudgeError(
                "Claude credentials are missing or invalid. Run "
                "`poetry run python -m src.evaluation.claude_oauth_judge`."
            ) from error


# A rate limit (429) or an overloaded API (529, 5xx) is not an answer. Wait and ask again.
RETRY_STATUSES = {429, 500, 502, 503, 529}
RETRIES = 6


class ClaudeOAuthJudge(Judge):
    def _post(self, body: dict) -> httpx.Response:
        for attempt in range(RETRIES + 1):
            try:
                response = httpx.post(
                    "https://api.anthropic.com/v1/messages", json=body, timeout=self.timeout,
                    headers={
                        "Authorization": f"Bearer {access_token()}",
                        "anthropic-version": "2023-06-01",
                        "anthropic-beta": "claude-code-20250219,oauth-2025-04-20",
                        "user-agent": "claude-cli/1.0.0", "x-app": "cli",
                    },
                )
            except httpx.HTTPError:
                if attempt == RETRIES:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
                continue
            if response.status_code not in RETRY_STATUSES or attempt == RETRIES:
                return response
            wait = response.headers.get("retry-after", "")
            time.sleep(
                float(wait) if wait.replace(".", "", 1).isdigit() else min(60, 10 * 2**attempt)
            )
        return response

    def identity(self) -> dict:
        return {**super().identity(), "transport": "claude-oauth"}

    def __call__(self, system: str, user: str, schema: dict | None = None) -> dict:
        output_config = {}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
        body = {
            "model": self.model.removeprefix("anthropic/").replace(".", "-"), "max_tokens": 16384,
            "system": [
                {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."},
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}},
            ],
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": user, "cache_control": {"type": "ephemeral"}}],
            }],
        }
        if os.environ.get("JUDGE_PROMPT_CACHE", "1") == "0":
            del body["system"][1]["cache_control"]
            del body["messages"][0]["content"][0]["cache_control"]
        if output_config:
            body["output_config"] = output_config
        try:
            response = self._post(body)
            response.raise_for_status()
            result = response.json()
            record_usage(self.model, result.get("usage"), result.get("stop_reason"))
            if result.get("stop_reason") != "end_turn":
                raise ValueError(f"Unexpected stop reason: {result.get('stop_reason')}")
            content = "".join(b["text"] for b in result["content"] if b["type"] == "text")
            answer = json.loads(_strip_code_fence(content))
            if not isinstance(answer, dict):
                raise TypeError("Judge answer is not a JSON object")
            return answer
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise JudgeError(f"Claude judge call failed: {error}") from error


if __name__ == "__main__":
    login()
