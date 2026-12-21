# CSM in a container. Targets:
#   cpu (default)  engine + csm / csm-probe            docker build -t csm .
#   gpu            + CuPy (NVIDIA, needs the NVIDIA     docker build -t csm:gpu --target gpu .
#                  Container Toolkit on the host)
#   gui            + desktop app (X11)                  docker build -t csm:gui --target gui .
# Run (photos in the current folder, outputs in ./out):
#   docker run --rm -v "$PWD:/data" csm /data -o /data/out
#   docker run --rm --gpus all -v "$PWD:/data" csm:gpu /data -o /data/out
#   docker run --rm -v "$PWD:/data" --entrypoint csm-probe csm /data -o /data/csm_probe.json
#   xhost +local: && docker run --rm -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v "$PWD:/data" csm:gui /data

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=4
WORKDIR /opt/csm
COPY pyproject.toml README.md ./
COPY src/engine src/engine
COPY src/gui src/gui
RUN pip install ".[dng]"
WORKDIR /data
ENTRYPOINT ["csm"]
CMD ["--help"]

FROM base AS gpu
RUN pip install "cupy-cuda13x[ctk]"

FROM base AS gui
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libglib2.0-0 libfontconfig1 libdbus-1-3 libxkbcommon-x11-0 \
        libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
        libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libx11-xcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install "/opt/csm[gui]"
ENTRYPOINT ["csm-gui"]
CMD []

FROM base AS cpu
