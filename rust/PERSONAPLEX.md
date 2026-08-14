# PersonaPlex Rust backend

This backend loads the official `nvidia/personaplex-7b-v1` artifacts directly
and serves multiple full-duplex sessions from one fixed-size model batch. Model
access is gated: accept the model terms on Hugging Face and export an
`HF_TOKEN` that can access the repository.

## Run

Start from the `rust` directory:

```bash
export HF_TOKEN=hf_...
export PERSONAPLEX_ISSUER_KEY='at-least-32-random-bytes'
cargo run --release --features cuda --bin moshi-backend -- \
  --config moshi-backend/personaplex.json persona-plex
```

The sample configuration uses HTTPS on port 8998. Missing model, tokenizer,
Mimi, voice, and web artifacts are resolved from the gated Hugging Face
repository at startup. A 48 GB or larger CUDA GPU is recommended for the BF16
model and batched streaming state.

Set `batch_size` in `moshi-backend/personaplex.json` before starting the
process. It is deliberately fixed for the lifetime of the engine so every
tick has stable tensor and KV-cache shapes. `enforce_realtime: true` runs a
full-batch warm-up through Mimi encode, PersonaPlex, and Mimi decode and refuses
to serve if a warmed iteration takes 80 ms or more. A later transient deadline
miss is logged and the global clock skips forward; it does not disconnect
otherwise healthy sessions.

At startup the backend also measures true sequence-prefill chunks of 1, 2, 4,
and so on, up to `prefill_max_chunk_size`. It stops once a measured chunk no
longer fits an 80 ms period. `prefill_guard_ms` reserves extra time for runtime
jitter; both values default to 64 positions and 5 ms respectively.

## Session tickets

Clients cannot join the model batch directly. A trusted website backend first
reserves a lane by calling:

```text
POST /api/session-tickets
Authorization: Bearer $PERSONAPLEX_ISSUER_KEY
Content-Type: application/json
```

The JSON body accepts these optional fields:

- `voice`, for example `NATF0.pt`
- `text_prompt`
- `text_temperature` and `text_topk`
- `audio_temperature` and `audio_topk`
- `seed`, or independent `text_seed` and `audio_seed`

Configuration defaults are used when voice or text parameters are omitted. The
response contains an opaque ticket that expires after 30 seconds and a fixed
`session_duration_seconds` value of 300. The website backend constructs
`wss://<public-host>/api/chat?ticket=<ticket>` and gives that URL to the browser.

The ticket reserves one batch lane, is consumed atomically before the WebSocket
upgrade, and cannot be replayed. An unused ticket releases its reservation on
expiration. Every redeemed session is closed and its lane reset five minutes
after redemption. While the engine has reservations but no active sessions, it
keeps the configured batch warm so a downclocked GPU cannot fail a client's
first tick; the cold warm-up latency is paid before ticket issuance completes.
The raw issuer key and ticket values are never logged.

Set `allowed_origins` to the exact website origins permitted to make WebSocket
upgrades. An empty list is intended only for development.

## Cloudflare Tunnel

For a named Cloudflare Tunnel, terminate public TLS at Cloudflare and keep the
Rust listener private:

```json
{
  "addr": "127.0.0.1",
  "port": 8998,
  "tls": false
}
```

Route the public hostname to `http://127.0.0.1:8998`. No public Vast port or
origin certificate is then required. A temporary end-to-end test can use:

```bash
cloudflared tunnel --url http://127.0.0.1:8998
```

Quick Tunnels are for testing; use a named tunnel and persistent hostname in
production. If `tls` remains true, the backend retains its standalone
self-signed HTTPS behavior.

## One synchronous clock

One dedicated engine thread owns the language model, Mimi, all lane caches, and
one monotonic 80 ms clock. There are no per-client inference loops.

At each tick the engine:

1. applies queued ticket reservations, redemptions, audio, and disconnects;
2. builds one fixed-size, lane-masked Mimi encoder batch;
3. performs one batched main-transformer step and sixteen sequential
   DepFormer slices, each slice batched across all lanes;
4. teacher-forces slices 8 through 15 with each lane's user audio;
5. performs one lane-masked Mimi decoder batch and dispatches the results;
6. if lanes are prompting, extends that same main-transformer forward with a
   measured 1/2/4/... prompt prefix in every prompting lane; live lanes advance
   only their first position and each prompt lane may stop at a different
   boundary.

An empty lane retains its KV and RNG state unchanged. A reused lane is reset in
the main transformer, Mimi encoder/decoder, delay ring, and both sampling RNGs.
Input queues are bounded by `max_buffer_frames`; on overflow, the oldest frame
is dropped so the service cannot accumulate unbounded conversational latency.

Prompting also advances on the same clock. Fully teacher-forced prompt
positions are passed to the main transformer as one causal sequence, while the
unused text output head and DepFormer are skipped. Chunks stop at the voice
delay-cache boundary. A live tick always advances at least one prompt position;
larger live-prefill chunks are selected from startup timings and halve after a
deadline miss, never below one. For each session the order matches the reference
implementation: cached voice embeddings, 0.5 seconds of fixed silence/sine
tokens, system-tagged text tokens, then another 0.5 seconds of silence/sine
tokens. The server sends `Ready` only after this sequence.

## Correctness checks

Run the deterministic unit and isolation suite:

```bash
cargo test -p moshi -p moshi-backend
cargo clippy -p moshi -p moshi-backend --all-targets -- -D warnings
```

To exercise the official PyTorch voice-prompt reader as well:

```bash
PERSONAPLEX_TEST_VOICE=/path/to/voices/NATM1.pt \
  cargo test -p moshi \
  personaplex::tests::loads_official_voice_prompt_when_configured -- --exact
```

The tests cover checkpoint-name translation, the reference delay-ring layout,
the special first cached voice embedding, scalar-versus-sequence prefill
equivalence, prompt chunk boundaries, batch-one versus batch-N token
equivalence, inactive-lane isolation, lane reset, ticket replay and expiration,
the five-minute session deadline, prompt tags, and missed-clock deadline
accounting. The startup warm-up adds end-to-end checkpoint, shape, OOM, and
real-time validation on the deployment GPU.
