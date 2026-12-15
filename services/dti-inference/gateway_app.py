"""Authenticated DTI gateway. Analyze only; no data path leaves this container."""

from __future__ import annotations

from services.common.gateway import build_gateway_app, run_gateway
from mcp_server import invoke_dti_analysis, mcp


app = build_gateway_app(
    title="Local DTI Imaging Gateway",
    analyze_fn=invoke_dti_analysis,
    modality="brain-dti",
    env_prefix="DTI",
    mcp=mcp,
)


if __name__ == "__main__":
    run_gateway(app, env_prefix="DTI", port=8103)
