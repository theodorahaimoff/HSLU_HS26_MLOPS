# One Dockerfile, three images from the same base, each with only the packages it needs (D8):
#
#   docker build -t unemployment-features .                    # feature pipeline (default)
#   docker build -t unemployment-model --target model .        # training and inference pipeline
#   docker build -t unemployment-ui --target ui .              # Streamlit app, deployed on Cloud Run
#
# No credentials in the images: bucket name, keys and tokens are supplied at run time.

FROM python:3.14-slim AS base

# uv, pinned to a version (not :latest), copied in from its official image
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Non-root user with a fixed uid/gid
RUN groupadd --gid 1001 app && useradd --uid 1001 --gid app --create-home app
WORKDIR /app
RUN chown app:app /app
USER app
# data/ must be writable by the app user for --offline runs (local store)
RUN mkdir -p /app/data/raw

# Dependencies first, in every image: these layers are only rebuilt when the lockfile changes.
# --locked fails the build if uv.lock and pyproject.toml disagree; --no-dev leaves out the development tools.
COPY --chown=app:app pyproject.toml uv.lock ./


FROM base AS ui
RUN uv sync --locked --no-dev --no-install-project --group ui
COPY --chown=app:app src ./src
COPY --chown=app:app streamlit_app.py ./
COPY --chown=app:app .streamlit ./.streamlit
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
# Cloud Run sends requests to 8080 by default
EXPOSE 8080
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8080", "--server.address=0.0.0.0"]


FROM base AS model
# LightGBM needs the OpenMP runtime, which the slim image does not have
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
USER app
RUN uv sync --locked --no-dev --no-install-project --group train
COPY --chown=app:app config ./config
COPY --chown=app:app src ./src
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
# docker run ... unemployment-model src.training_pipeline.train   or   src.inference_pipeline.predict (default)
ENTRYPOINT ["python", "-m"]
CMD ["src.inference_pipeline.predict"]


# Last stage = default image
FROM base AS features
RUN uv sync --locked --no-dev --no-install-project
COPY --chown=app:app src ./src
# Lets the manifest of every feature version name the commit that built it
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
# Exec form, so the process receives SIGTERM directly. Arguments after the image name are passed on.
ENTRYPOINT ["python", "-m", "src.feature_pipeline.run"]
