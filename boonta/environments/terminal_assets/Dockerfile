FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends tmux \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home agent

COPY supervisor.py /usr/local/lib/boonta-terminal-supervisor.py

USER 1000:1000
WORKDIR /workspace
