FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY services/__init__.py /app/services/__init__.py
COPY services/common/ /app/services/common/
COPY services/mri-inference/ /app/

# CPU-only torch — this service never needs a GPU (verified in the MRI spike:
# hippodeep runs a full 5-pass TTA case in ~17s on CPU alone).
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# The DLBS NIfTI data is mounted read-only at runtime (docker compose), never baked into
# the image.

EXPOSE 8101

ENV MRI_MCP_HOST=0.0.0.0 \
    MRI_MCP_PORT=8101 \
    MRI_DATA_ROOT=/data/dlbs

CMD ["sh", "-c", "export MRI_MCP_PORT=\"${PORT:-8101}\"; exec python gateway_app.py"]
