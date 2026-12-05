# Reproducible image: base pinned by digest, dependencies hash-locked
# (pip --require-hashes), deterministic hashing, and the full invariant test
# suite runs at BUILD time so a broken build can never produce an image.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_PROFILE=ci

WORKDIR /app

COPY requirements.lock ./
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# fail the build if any unit / property / invariant test fails
RUN python -m pytest -q -p no:cacheprovider

RUN useradd --create-home --uid 10001 mm && mkdir -p /app/reports && chown -R mm /app
USER mm

# default: full end-to-end evaluation on the sample scenario suite -> /app/reports
ENTRYPOINT ["python", "-m", "mmagent"]
CMD ["run", "--out", "/app/reports"]
