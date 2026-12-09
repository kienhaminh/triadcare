"""Select the configured judge transport."""

from src.evaluation.judge import Judge, JudgeError
from src.infra.config.evaluation import judge_settings


def judge_from_env(*, require_key: bool = True) -> Judge:
    settings = judge_settings()
    if settings.transport == "claude-code":
        from src.evaluation.claude_code_judge import ClaudeCodeJudge

        return ClaudeCodeJudge(
            model=settings.model, api_key="", reasoning_effort=settings.reasoning_effort
        )
    if settings.transport == "claude-oauth":
        from src.evaluation.claude_oauth_judge import ClaudeOAuthJudge

        return ClaudeOAuthJudge(
            model=settings.model, api_key="", reasoning_effort=settings.reasoning_effort
        )
    if settings.transport == "subagent":
        from src.evaluation.agent_grading import agent_judge

        return agent_judge()
    if settings.transport == "openrouter":
        return Judge.from_env(require_key=require_key)
    raise JudgeError(f"Unknown judge transport: {settings.transport}")
