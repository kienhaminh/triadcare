"""Authenticated PET gateway. Analyze only; no data path leaves this container."""

from __future__ import annotations

from services.common.gateway import build_gateway_app, run_gateway
from mcp_server import invoke_pet_analysis, mcp


app = build_gateway_app(
    title="Local PET Imaging Gateway",
    analyze_fn=invoke_pet_analysis,
    modality="brain-pet",
    env_prefix="PET",
    mcp=mcp,
)


if __name__ == "__main__":
    run_gateway(app, env_prefix="PET", port=8102)
