"""Shared code for the MRI/PET/DTI inference services.

Each service Dockerfile copies this package under the ``services`` package
(WORKDIR /app), so ``from services.common... import ...`` works.
"""
