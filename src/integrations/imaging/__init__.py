"""Radiologist imaging tools over the local MRI, PET, and DTI inference gateways."""

from __future__ import annotations

from src.infra.config import ConfigError
from src.infra.config.imaging import ImagingSettings, imaging_settings


class ImagingError(ValueError):
    """A safe error suitable for returning to an agent or user."""


def settings() -> ImagingSettings:
    """Return the imaging configuration; an invalid value raises ImagingError."""
    try:
        return imaging_settings()
    except ConfigError as error:
        raise ImagingError(str(error)) from None
