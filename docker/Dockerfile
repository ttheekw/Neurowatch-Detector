# syntax=docker/dockerfile:1
# NeuroWatch Detect container image, built from the release .deb (the build
# context is a folder holding this file and nw-detect.deb). Linux hosts.
#
# It listens on a private socket in a folder shared with the NeuroWatch
# container; no network port is opened. Both containers run as the same user:
# each accepts only its own. NeuroWatch's docs/docker.md has the Compose file.
# Pinned by digest (the multi-architecture index); the tag is for reading.
FROM ubuntu:24.04@sha256:9c7f200c07e3d4a03e7249d2c16bf66a51120fb876aa2242cf31451412543289

LABEL org.opencontainers.image.title="NeuroWatch Detect" \
      org.opencontainers.image.description="NeuroWatch's object detection plugin" \
      org.opencontainers.image.source="https://github.com/ttheekw/Neurowatch-Detector" \
      org.opencontainers.image.url="https://neurowatch.app" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG DEBIAN_FRONTEND=noninteractive
# The package is only lent to this step, and the install logs are removed: the
# image holds what it runs, nothing else (scripts/check_image.py).
RUN --mount=type=bind,source=nw-detect.deb,target=/mnt/nw-detect.deb set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends /mnt/nw-detect.deb ca-certificates tini \
        libva2 libva-drm2 libdrm2 libgudev-1.0-0; \
    rm -rf /var/lib/apt/lists/* /var/cache/ldconfig/* /var/cache/apt/*.bin; \
    find /var/log -type f -delete; \
    mkdir -p /data /run/plugin/neurowatch/plugins; \
    chown -R 1000:1000 /data /run/plugin; \
    chmod -R 0775 /data /run/plugin; \
    nw-detect --version

# /data keeps the plugin's identity key: NeuroWatch's approval is for that key,
# so a new container with the same folder needs no new approval.
ENV LANG=C.UTF-8 \
    HOME=/data \
    XDG_STATE_HOME=/data/state \
    XDG_DATA_HOME=/data/share \
    XDG_CONFIG_HOME=/data/config \
    XDG_CACHE_HOME=/data/cache \
    XDG_RUNTIME_DIR=/run/plugin
VOLUME ["/data"]
USER 1000:1000
WORKDIR /data
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD ["perl", "-MIO::Socket::UNIX", "-e", "exit !IO::Socket::UNIX->new('/run/plugin/neurowatch/plugins/nw-detect.sock')"]
ENTRYPOINT ["/usr/bin/tini", "--", "nw-detect"]
