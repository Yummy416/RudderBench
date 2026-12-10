ARG BASE_IMAGE=node@sha256:fdddfb3e688158251943d52eba361de991548f6814007acba4917ae6b512d6be
FROM ${BASE_IMAGE}
USER 0
ARG CLIENT=codex-cli
COPY deployment/locks /opt/rudderbench/locks
COPY deployment/environment.lock.json deployment/install_client.py /opt/rudderbench/
RUN --mount=type=cache,id=rudderbench-upstream,target=/opt/rudderbench-cache,uid=1000,gid=1000 python3 -B /opt/rudderbench/install_client.py install "$CLIENT"
LABEL org.rudderbench.client="$CLIENT"
# The runner selects the client UID and the read-only worker entry point.
USER 1000:1000
