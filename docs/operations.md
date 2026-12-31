# Operating `blocksd`

How to build, run, observe and troubleshoot the Blocks daemon. What the daemon *does* is in
[06-architecture-specification.md](06-architecture-specification.md); this page is the runbook.

Supported platforms: macOS and Linux. There is no Windows build.

## 1. Build

No extra tooling is needed beyond a stable Rust toolchain.

```sh
# From the repository root. --locked makes the committed Cargo.lock the build.
cargo build --release --locked -p blocksd -p blocks-mcp -p blocks-cli
```

This produces three binaries in `target/release/`:

| Binary | Use |
| :--- | :--- |
| `blocksd` | The daemon |
| `blocks-mcp` | MCP stdio server for AI agents |
| `blocks` | CLI: `info`, `solve`, `check-package`, `mcp` (same as `blocks-mcp`), `serve` (same as `blocksd`) |

To install them, copy the three files somewhere on `PATH`. They have no runtime data files.

**Release artifacts.** `.github/workflows/release-binaries.yml` runs the same command on an Apple
Silicon macOS runner (`aarch64-apple-darwin`) and an x86_64 Linux runner
(`x86_64-unknown-linux-gnu`, built on Ubuntu 22.04, so glibc 2.35 or newer is required) and
uploads `blocks-<version>-<target>.tar.gz` plus a `.sha256` file as workflow artifacts. Nothing is
published as a GitHub Release.

The macOS artifacts are **not signed and not notarised**. The workflow has a placeholder
notarisation step that is skipped while the `APPLE_NOTARY_KEY` secret is absent, and fails
deliberately if the secret is added before the step is implemented. A binary downloaded through a
browser will be quarantined by Gatekeeper; clear it with `xattr -d com.apple.quarantine <file>` or
build from source.

## 2. Start and stop

```sh
blocksd                                  # defaults: Unix socket + HTTP on 127.0.0.1:27184
blocksd --workspace-root ~/cad/project   # also allow file paths under that directory
blocks serve --http none                 # same daemon; Unix socket only
```

On start the daemon writes one JSON line to stderr:

```json
{"ts_ms":…,"level":"info","event":"daemon_ready","pid":…,"version":"…","backend":"…","socket":"…","pidfile":"…","http":"127.0.0.1:27184","token_file":"…","workspace_roots":[…],"idle_timeout_s":900,"max_body_bytes":268435456}
```

Wait for that line (or poll `GET /v1/live`) before sending requests.

Stop it with `SIGTERM` or `SIGINT` (Ctrl-C). It cancels running and queued jobs, waits up to five
seconds for them to stop, removes its socket, token file and pidfile, and exits 0. It also exits 0
by itself after `--idle-timeout-s` seconds without a request (default 900; `0` disables this), so
a client must be prepared to start it again.

Exit codes: `0` normal stop, `1` start-up or runtime failure (the reason is logged as
`daemon_start_failed` or `daemon_stopping`), `2` bad command line or bad workspace root.

Only one daemon can serve a given socket path. A second one exits with
`another blocksd instance (pid N) is already running`.

## 3. Flags

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--socket PATH` | `<runtime dir>/blocks.sock` | Unix socket path |
| `--http HOST:PORT` or `none` | `127.0.0.1:27184` | HTTP bind address; `none` disables HTTP |
| `--allow-remote` | off | Permit a non-loopback `--http` address. HTTP is plain text: the token is then visible on the network |
| `--allowed-host HOST:PORT` | — | Extra accepted `Host` header (repeatable; only with `--allow-remote`) |
| `--token-file PATH` | `$BLOCKS_TOKEN_FILE`, else `<runtime dir>/http-token` | Where the bearer token is written |
| `--workspace-root DIR` | none | Allow client file paths inside `DIR` (repeatable) |
| `--memory-mb N` | 1024 | Engine memory budget, MiB |
| `--idle-timeout-s N` | 900 | Exit after N idle seconds; `0` = never |
| `--max-body-mb N` | 256 | Largest HTTP body / socket line, MiB |
| `--request-timeout-s N` | 30 | Deadline to receive one whole HTTP request |
| `--max-connections N` | 64 | Concurrent connections per transport |
| `--max-queued-jobs N` | 32 | Jobs allowed to wait behind the running one |

Environment variables:

| Variable | Meaning |
| :--- | :--- |
| `BLOCKS_RUNTIME_DIR` | Runtime directory. Otherwise `$XDG_RUNTIME_DIR/blocks`, otherwise `/tmp/blocks-<uid>` |
| `BLOCKS_TOKEN_FILE` | Token file path (the flag wins) |
| `BLOCKS_WORKSPACE_ROOTS` | `:`-separated workspace roots, added to any `--workspace-root` flags |

`blocksd --help` prints the authoritative list for the binary you have.

## 4. Runtime files

All live in the runtime directory, which is created mode 0700 and refused if someone else owns it.

| File | Mode | Lifetime |
| :--- | :--- | :--- |
| `blocks.sock` | 0600 | Created on start, removed on exit |
| `blocks.sock.pid` | 0600 | Single-instance lock (`<socket path>.pid`), holds the daemon's pid |
| `http-token` | 0600 | Written on start when HTTP is enabled, removed on exit |

Files left by a daemon that was killed with `SIGKILL` are cleaned up by the next start
(`stale_socket_removed` / `stale_file_removed` in the log). A socket that a live process is still
serving is never removed.

## 5. The token

Every HTTP route except `GET /v1/live` needs `Authorization: Bearer <token>`.

- The token is **generated fresh on every launch**. A client must re-read the token file after
  each daemon start; a cached token from a previous run gets `401 unauthorized`.
- Read it from the `token_file` path in the `daemon_ready` log line. If the daemon was started
  without `--token-file`, `blocks info` prints the same default path as `default_token_file`
  (it applies `BLOCKS_TOKEN_FILE` and the runtime-directory rules for the environment it runs in):

```sh
TOKEN="$(cat /path/from/daemon_ready/http-token)"
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:27184/v1/health
```

- Anyone who can read the file can use the daemon as you. Do not copy it into logs, shell
  history or issue reports.
- The Unix socket needs no token; it is protected by file mode and a peer-uid check.

## 6. Workspace roots

Clients may name files: mesh files and design-package folders to load, folders to export into.
The daemon refuses every such path unless it lies inside a workspace root.

- **The default is no roots**, so file-path sources and exports are off until you pass
  `--workspace-root` or set `BLOCKS_WORKSPACE_ROOTS`.
- A path with a `..` component is always refused. Symlinks are resolved before the check.
- The refusal (`path_not_allowed`, HTTP 403) reads the same whether or not the path exists.
- Sprint's verify route sends the mesh in the request body and needs no root.
- `blocks-mcp` and `blocks mcp` use their working directory as the root when none is given.

## 7. Logs

One JSON object per line on **stderr**, each with `ts_ms`, `level` (`info`, `warn`, `error`) and
`event`. The daemon does not write log files or rotate anything; redirect stderr (or let launchd /
systemd capture it).

| Event | When |
| :--- | :--- |
| `daemon_ready`, `daemon_stopping`, `daemon_stopped` | Life cycle; `daemon_stopping` carries the reason |
| `daemon_start_failed` | Start-up failed; `step` and `error` say where |
| `remote_http_enabled` | Warning: bound to a non-loopback address |
| `http_request` | One line per HTTP request |
| `job_submitted`, `job_started`, `job_finished` | Job life cycle |
| `job_rejected` | Queue full (`busy`) |
| `job_cancel_requested`, `job_cancel_all_requested` | Cancellation |
| `job_panicked`, `session_rebuilt`, `session_rebuild_failed` | A job panicked; all model and study ids are gone and clients must reload |
| `ipc_peer_rejected`, `ipc_peer_unverifiable` | A socket connection from another uid, or one whose uid could not be read |
| `stale_socket_removed`, `stale_file_removed` | Start-up cleanup |
| `http_accept_error`, `ipc_accept_error`, `*_thread_spawn_failed` | Resource exhaustion |
| `daemon_exit_with_running_job` | A solve did not stop within the 5 s shutdown grace |

`http_request` lines carry the request id, peer address, method, path, status and duration. No
headers and no bodies are logged, so the bearer token does not appear in the log.

## 8. Health and metrics

```sh
curl -s http://127.0.0.1:27184/v1/live                                   # no token: {name, version}
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:27184/v1/health
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:27184/v1/metrics
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:27184/v1/capabilities
```

`/v1/health` answers while a solve is running. Fields worth watching:

- `status` — `ok`; the route returns 503 when the solver worker is down.
- `api_version` — `3`. A client built for another version should refuse to continue.
- `session_generation` — increments each time a panic forced a session rebuild. If it changes,
  every model and study id the client holds is invalid.
- `capabilities_hash` — changes when `/v1/capabilities` changes.
- `backend` — the GPU adapter, or `cpu (rayon)`.

`/v1/metrics` is a JSON document of counters (not Prometheus text): `uptime_s`, `idle_s`,
`session_generation`, `worker_alive`, `connections_open`, and groups `http` (`requests`,
`responses_2xx/4xx/5xx`, `auth_failures`, `host_rejections`, `origin_rejections`,
`connections_rejected`, `timeouts`, `oversize`), `ipc` (`connections`, `peer_rejections`,
`connections_rejected`), `rpc` (`calls`, `errors`) and `jobs` (`queued`, `running`,
`queue_capacity`, `submitted`, `succeeded`, `failed`, `cancelled`, `panicked`, `rejected_busy`).
All are monotonic since start except `connections_open`, `queued` and `running`.

Things to alert on: `jobs.panicked` rising, `http.auth_failures` rising (a client with a stale
token, or something probing), `jobs.rejected_busy` rising (clients submitting faster than one
solver can work).

## 9. Jobs and cancelling

```sh
H="Authorization: Bearer $TOKEN"; U=http://127.0.0.1:27184
curl -s -H "$H" "$U/v1/jobs"                                  # list
curl -s -H "$H" "$U/v1/jobs/<id>"                             # status
curl -s -H "$H" "$U/v1/jobs/<id>/result?wait_ms=5000"         # long-poll, at most 60 s
curl -s -H "$H" -X POST "$U/v1/jobs/<id>/cancel"              # cancel
curl -s -H "$H" -X DELETE "$U/v1/studies/<study_id>"          # free a study's memory
curl -s -H "$H" -X DELETE "$U/v1/models/<model_id>"           # free a model and its studies
```

There is one solver worker: jobs run one at a time, in submission order.

## 10. Troubleshooting

| Symptom | Cause | What to do |
| :--- | :--- | :--- |
| `another blocksd instance (pid N) is already running` | A daemon already serves that socket | Use it, stop it (`kill N`), or start the second with a different `--socket` and `--http` |
| Start fails at `runtime directory` | The runtime directory exists but is owned by another user or is not private | Set `BLOCKS_RUNTIME_DIR` to a directory you own; do not loosen the check |
| Start fails binding HTTP | Port 27184 is taken | `--http 127.0.0.1:<other port>` and point the client at it, or `--http none` |
| Start refuses a non-loopback `--http` | Remote binding is off by default | Add `--allow-remote` only on a network you trust; there is no TLS |
| `401 unauthorized` | Missing header, or a token from an earlier launch | Re-read the token file |
| `403 forbidden_host` | `Host` header is not `127.0.0.1:<port>`, `localhost:<port>` or `[::1]:<port>` | Call the daemon by one of those names; a proxy needs `--allow-remote --allowed-host` |
| `403 forbidden_origin` | The request has an `Origin` header (it came from a browser page) | Browsers are refused by design; call from a native client |
| `403 path_not_allowed` | The path is outside every workspace root, or contains `..` | Start with `--workspace-root <dir>` |
| `404 route_not_found` on `POST /solve` | Client written for API version 2 or earlier | Use `POST /v1/sprint/verify` |
| `-32601 method_not_found` for `export_puzzle` | Renamed in version 3 | Use `export_study_bundle` |
| `422` naming the manifest `schema_version`, or `400` naming `type` / `pressure_pa` / `units` | The Sprint manifest is not schema 0.2 | Update the client; 0.1 (`type`, `pressure_pa`, optional `units`) is not accepted |
| `404 not_found` for ids that worked a moment ago | The daemon restarted (idle timeout), or a panic rebuilt the session (`session_generation` changed) | Reload the geometry and reconfigure |
| `409 not_solved` | Never solved, or the result was evicted to stay inside the memory budget | Solve again; raise `--memory-mb` if it keeps happening |
| `409 job_id_conflict` | `client_job_id` is still in the job table | Use a fresh id per request |
| `422 memory_budget_exceeded` | The study does not fit the budget at that voxel size | Use a coarser voxel size or a smaller fluid domain, or raise `--memory-mb` |
| `422 ill_posed` | The study cannot have a unique answer (no support, no inlet, a load on an empty region, …) | The message names what is missing |
| `503 busy` | More than `--max-queued-jobs` jobs are waiting | Retry later; cancel jobs nobody is waiting for |
| `503` from `/v1/health` | The solver worker is down; the daemon is about to exit with code 1 | Restart it and report the preceding `error` log lines |
| `500 internal_panic` | A bug. The job failed and the session was rebuilt | Reload; keep the `job_panicked` log line for the bug report |
| `backend` is `cpu (rayon)` on a machine with a GPU | No usable `wgpu` adapter was found | Results are still valid; fluid and CHT solves are slower |
| The daemon disappears | Idle timeout | `--idle-timeout-s 0`, or have the client start it on demand |

When reporting a problem include: the `daemon_ready` line, the failing request's `http_request`
and `job_*` lines, the response body (it contains `error_code` and `message`), and the output of
`blocks info`. Remove the token-file *contents* if they appear anywhere; the path is fine.

## 11. Compatibility

- The API is versioned by `api_version` in `/v1/health` (currently 3). Version 3 removed
  `POST /solve`, the RPC method `export_puzzle`, the manifest fields `type` and `pressure_pa`, and
  Sprint manifest schema 0.1. There are no compatibility aliases.
- JSON Schemas for the verify request, verify response and error body are in `schemas/` and are
  checked against the code by `cargo test -p blocksd --test schemas`.
