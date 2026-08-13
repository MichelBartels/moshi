# PersonaPlex Rust backend

This backend loads the official `nvidia/personaplex-7b-v1` artifacts directly
and serves multiple full-duplex sessions from one fixed-size model batch. Model
access is gated: accept the model terms on Hugging Face and export an
`HF_TOKEN` that can access the repository.

## Run

Start from the `rust` directory:

```bash
export HF_TOKEN=hf_...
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
to serve if a warmed iteration takes 80 ms or more.

The web client connects to `/api/chat`. These optional query parameters select
the persona and sampling stream:

- `voice_prompt`, for example `NATF0.pt`
- `text_prompt`
- `text_temperature` and `text_topk`
- `audio_temperature` and `audio_topk`
- `seed`, or independent `text_seed` and `audio_seed`

Configuration defaults are used when voice or text parameters are omitted.

## One synchronous clock

One dedicated engine thread owns the language model, Mimi, all lane caches, and
one monotonic 80 ms clock. There are no per-client inference loops.

At each tick the engine:

1. applies queued joins, audio, and disconnects;
2. builds one fixed-size, lane-masked Mimi encoder batch;
3. performs one batched main-transformer step and sixteen sequential
   DepFormer slices, each slice batched across all lanes;
4. teacher-forces slices 8 through 15 with each lane's user audio;
5. performs one lane-masked Mimi decoder batch and dispatches the results.

An empty lane retains its KV and RNG state unchanged. A reused lane is reset in
the main transformer, Mimi encoder/decoder, delay ring, and both sampling RNGs.
Input queues are bounded by `max_buffer_frames`; on overflow, the oldest frame
is dropped so the service cannot accumulate unbounded conversational latency.

Prompting also advances on the same clock. For each session the order matches
the reference implementation: cached voice embeddings, 0.5 seconds of fixed
silence/sine tokens, system-tagged text tokens, then another 0.5 seconds of
silence/sine tokens. The server sends `Ready` only after this sequence.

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
the special first cached voice embedding, batch-one versus batch-N token
equivalence, inactive-lane isolation, lane reset, prompt tags, and missed-clock
deadline accounting. The startup warm-up adds end-to-end checkpoint, shape,
OOM, and real-time validation on the deployment GPU.
