FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY services/__init__.py /app/services/__init__.py
COPY services/common/ /app/services/common/
COPY services/dti-inference/ /app/

RUN pip install --no-cache-dir -r requirements.txt

# The DLBS NIfTI data is mounted read-only at runtime (docker compose), never baked into
# the image. The MNI152 template is vendored in services/dti-inference/atlas/. No JHU atlas
# is vendored; see atlas/NOTICE.md.

EXPOSE 8103

ENV DTI_MCP_HOST=0.0.0.0 \
    DTI_MCP_PORT=8103 \
    DTI_DATA_ROOT=/data/dlbs

CMD ["sh", "-c", "export DTI_MCP_PORT=\"${PORT:-8103}\"; exec python gateway_app.py"]
