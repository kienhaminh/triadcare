"""Run the research judge through the user's Claude Code subscription."""

import json
import os
import subprocess
import tempfile
from threading import BoundedSemaphore

from src.evaluation.judge import Judge, JudgeError
from src.evaluation.judge_usage import record_usage


# Share one CLI slot across all scoring threads in this Python process.
_CLI_SLOT = BoundedSemaphore(1)


class ClaudeCodeJudge(Judge):
    def identity(self) -> dict:
        return {**super().identity(), "transport": "claude-code"}

    def __call__(self, system: str, user: str, schema: dict | None = None) -> dict:
        model = self.model.removeprefix("anthropic/").replace(".", "-")
        command = [
            "claude",
            "-p",
            "--model",
            model,
            "--system-prompt",
            system,
            "--safe-mode",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--output-format",
            "json",
        ]
        if schema is not None:
            command.extend(["--json-schema", json.dumps(schema)])
        if self.reasoning_effort:
            command.extend(["--effort", self.reasoning_effort])
        # Use the CLI login. Exclude API keys, provider overrides, and project settings.
        # The CLI finds its login in the macOS keychain by USER; without it, it reads a stale file.
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "USER", "TMPDIR", "LANG", "CLAUDE_CONFIG_DIR")
            if k in os.environ
        }
        try:
            with _CLI_SLOT, tempfile.TemporaryDirectory(prefix="claude-judge-") as directory:
                result = subprocess.run(
                    command,
                    input=user,
                    text=True,
                    capture_output=True,
                    cwd=directory,
                    env=env,
                    timeout=self.timeout,
                    check=False,
                )
            if result.returncode:
                raise JudgeError(f"Claude Code judge exited with status {result.returncode}.")
            body = json.loads(result.stdout)
            if body.get("is_error"):
                raise JudgeError(f"Claude Code judge failed ({body.get('subtype')}).")
            record_usage(self.model, body.get("usage"), body.get("stop_reason"))
            answer = body.get("structured_output")
            if answer is None:
                answer = json.loads(body["result"])
            if not isinstance(answer, dict):
                raise ValueError("Expected a JSON object.")
            return answer
        except (OSError, subprocess.TimeoutExpired, KeyError, TypeError, ValueError) as error:
            raise JudgeError(f"Claude Code judge failed: {type(error).__name__}.") from error
