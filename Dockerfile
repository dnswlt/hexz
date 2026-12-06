# Build the Go game server.
FROM golang:1.26-bookworm AS builder

# Create and change to the app directory.
WORKDIR /app

# brotli compresses the WASM module (see below).
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends brotli && \
    rm -rf /var/lib/apt/lists/*

# Retrieve application dependencies.
# This allows the container build to reuse cached dependencies.
# Expecting to copy go.mod and if present go.sum.
COPY go.* ./
RUN go mod download

# Copy local code to the container image.
COPY . ./

# Build the binary. VCS_REVISION (e.g. the git commit) versions the URLs of
# static resources, so browsers can cache them until the next deploy. .git is
# not in the build context, so Go cannot stamp the revision itself. Without
# VCS_REVISION, a hash of the sources serves the same purpose.
ARG VCS_REVISION
RUN rev="${VCS_REVISION:-src-$(find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-8)}" && \
    echo "Build revision: $rev" && \
    go build -v -ldflags "-X main.buildRevision=$rev" -o server ./cmd/server

# Build the WASM CPU player used by -cpu-player-mode=wasm. The server delivers
# the precompressed module: Brotli (.br, ~29% smaller than gzip) to browsers
# that accept it, gzip (.gz) otherwise. wasm_exec.js must come from the same
# Go toolchain that built the module, so replace the checked-in copy.
RUN mkdir -p resources/wasm && \
    GOOS=js GOARCH=wasm go build -o resources/wasm/hexz.wasm ./cmd/wasm && \
    brotli -q 11 -k resources/wasm/hexz.wasm && \
    gzip -9 -f resources/wasm/hexz.wasm && \
    cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" resources/js/wasm_exec.js

# Use the official Debian slim image for a lean production container.
# https://hub.docker.com/_/debian
# https://docs.docker.com/develop/develop-images/multistage-build/#use-multi-stage-builds
FROM debian:bookworm-slim
RUN set -x && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# Copy the binary to the production image from the builder stage.
COPY --from=builder /app/server /app/server
# Copy static resources, too.
COPY --from=builder /app/resources /app/resources

# Run the server in its "home" directory.
WORKDIR /app

CMD ["/app/server", "-cpu-think-time=5s", "-cpu-max-flags=-1", "-remove-delay=1m", "-inactivity-timeout=1h"]
