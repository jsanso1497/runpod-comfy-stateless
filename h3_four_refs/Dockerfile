# syntax=docker/dockerfile:1
# The action resolves the user-tested startup-fix tag to this immutable digest.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
COPY . /opt/h3-four-refs/
RUN python /opt/h3-four-refs/patch_image.py --base-image "$BASE_IMAGE"
RUN python -m swapkit.four_references --finalize
RUN python -m compileall -q /opt/h3-swap/swapkit /opt/h3-swap/custom_nodes /opt/h3-four-refs \
    && python -m swapkit.check --static \
    && python -m swapkit.chain_refresh_check --static
# Inherit the working tini entrypoint, authentication gateway and startup fixes.
WORKDIR /workspace
