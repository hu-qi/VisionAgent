# Local container image for the VisionAgent Rust API.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p visionagent-api --locked

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/target/release/visionagent-api /app/visionagent-api
ENV VISIONAGENT_DATA_DIR=/data \
    VISIONAGENT_ARTIFACTS_DIR=/data/artifacts \
    VISIONAGENT_ADDR=0.0.0.0:8080
RUN mkdir -p /data/artifacts
VOLUME ["/data"]
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1
ENTRYPOINT ["/app/visionagent-api"]