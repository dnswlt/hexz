# Production deployment

The complete Hexz ML application runs on a CUDA-capable host as one Docker
Compose project. PostgreSQL, Redis and the C++ gRPC service are private Compose
services; only the Go server is published by default.

A lighter stack without a GPU or CPU server, in which single-player games use
the Go MCTS player in the browser (WASM), is described under
[Browser CPU player stack](#browser-cpu-player-stack-wasm).

## First start

```bash
cp .env.example .env
# Replace HEXZ_POSTGRES_PASSWORD in .env with a long random value.
docker compose up -d
docker compose ps
```

Compose uses the repository-backed rich checkpoint 60. On a clean machine it
builds the Go and C++ images when they are absent; a compatible existing CUDA
image is reused. PostgreSQL initializes `sql/schema.sql` only when its named
volume is empty.

Keep `.env` with the host deployment state and do not casually change its
database password after PostgreSQL has initialized. It is ignored by Git.

The application is then available at:

```text
http://localhost:8080/hexzml
```

## Everyday operation

```bash
# Start or reconcile everything after pulling new code.
docker compose up -d

# Inspect health and logs.
docker compose ps
docker compose logs -f game cpuserver

# Stop the application without deleting containers or data.
docker compose stop

# Remove containers and the private network, retaining named volumes.
docker compose down
```

Do not add `--volumes` to `docker compose down` unless the PostgreSQL and Redis
data are intentionally being destroyed. With `restart: unless-stopped`, the
application returns after a host or Docker restart unless it was manually
stopped.

Rebuild only the Go service after source changes:

```bash
HEXZ_VCS_REVISION=$(git rev-parse HEAD) docker compose build game
docker compose up -d game
```

`HEXZ_VCS_REVISION` versions the URLs of static resources (`?v=<revision>`).
Browsers cache versioned resources for a year, so a new revision is what makes
them load new JavaScript and WASM after a deploy. If it is not set, the image
uses a hash of the sources instead, which also changes with every code change.

Rebuilding `cpuserver` is much slower and is needed only after C++ changes:

```bash
docker compose build cpuserver
docker compose up -d cpuserver game
```

## Browser CPU player stack (WASM)

`compose.wasm.yaml` runs the Go server with its own PostgreSQL and Redis. In
single-player games the browser downloads the Go MCTS player as WebAssembly
(about 1.5 MB, Brotli-compressed) and computes the CPU moves itself, so the
stack fits on a small VM. Its project name, image, port (8081) and volumes are
separate from `compose.yaml`, so both stacks can run on the same host.

```bash
cp .env.example .env
# Replace HEXZ_POSTGRES_PASSWORD in .env with a long random value.
HEXZ_VCS_REVISION=$(git rev-parse HEAD) docker compose -f compose.wasm.yaml up -d --build
docker compose -f compose.wasm.yaml ps
```

Run the same `up -d --build` command to deploy new code. Only the game image is
rebuilt; PostgreSQL and Redis keep running, so games in progress are retained.

The application is then available at `http://localhost:8081/hexz`. The port is
bound to localhost only; set `HEXZ_WASM_BIND_ADDRESS`, `HEXZ_WASM_PORT` or
`HEXZ_WASM_URL_PATH_PREFIX` in `.env` to change that. The backup commands below
work for this stack with `-f compose.wasm.yaml` after `docker compose`.

## Backups

The model is in Git. PostgreSQL holds durable game history and user data. Redis
holds live game/session state and persists it to its named volume using AOF.

Create a PostgreSQL dump:

```bash
mkdir -p backups
docker compose exec -T postgres pg_dump -U hexz -d hexz -Fc \
  > backups/hexz-$(date +%Y%m%d-%H%M%S).dump
```

Restore a dump into an initialized, otherwise disposable database:

```bash
docker compose stop game
docker compose exec -T postgres dropdb -U hexz --if-exists hexz
docker compose exec -T postgres createdb -U hexz hexz
docker compose exec -T postgres pg_restore -U hexz -d hexz --clean --if-exists \
  < backups/hexz.dump
docker compose start game
```

TLS termination and reverse-proxy configuration are environment-specific and
intentionally not stored in this repository.
