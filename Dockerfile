# build env
FROM golang:1.26 AS build-env
COPY go.mod go.sum /src/
WORKDIR /src
RUN go mod download
COPY . .
ARG release=
# cgo is on (make build default): leanXMSS links a static library with the gcc of this image.
RUN make build ${release:+VERSION=$release}

# final stage
FROM debian:stable-slim
WORKDIR /app
ENV PATH="$PATH:/app"
# No CUDA packages: with `docker run --gpus all` the NVIDIA container toolkit mounts
# libcuda.so.1 and the OpenCL driver of the GPU into the container. It does not mount the
# OpenCL loader (libOpenCL.so.1) that finds this driver, so the image brings its own.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ocl-icd-libopencl1 \
 && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY --from=build-env /src/bin/eth2-val-tools /app/
ENTRYPOINT ["./eth2-val-tools"]
