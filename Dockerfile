FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ADD . /app

WORKDIR /app
RUN uv sync --locked

CMD ["bash", "scripts/train-best-configuration.sh"]