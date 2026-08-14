// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

use crate::{standalone, stream_both, StandaloneArgs};
use anyhow::{Context, Result};
use axum::extract::ws;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64ct::{Base64UrlUnpadded, Encoding};
use candle::{Device, Tensor};
use futures_util::StreamExt;
use rand::RngCore;
use sha3::{Digest, Sha3_256};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TICK_PERIOD: Duration = Duration::from_millis(80);
const WARMUP_DISCARD_STEPS: usize = 2;
const WARMUP_MEASURE_STEPS: usize = 4;
const PREFILL_MEASURE_STEPS: usize = 2;
const TICKET_BYTES: usize = 32;
const TICKET_TTL: Duration = Duration::from_secs(30);
const SESSION_DURATION: Duration = Duration::from_secs(5 * 60);
const SESSION_EXPIRED_CLOSE_CODE: u16 = 4003;
const MODEL_FAILURE_CLOSE_CODE: u16 = 1011;

fn default_hf_repo() -> String {
    "nvidia/personaplex-7b-v1".to_string()
}

fn default_batch_size() -> usize {
    1
}

fn default_buffer_frames() -> usize {
    3
}

fn default_prefill_max_chunk_size() -> usize {
    64
}

fn default_prefill_guard_ms() -> u64 {
    5
}

fn default_voice() -> String {
    "NATF0.pt".to_string()
}

fn default_text_prompt() -> String {
    "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
        .to_string()
}

fn default_true() -> bool {
    true
}

fn default_ticket_issuer_env() -> String {
    "PERSONAPLEX_ISSUER_KEY".to_string()
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub instance_name: String,
    #[serde(default = "default_hf_repo")]
    pub hf_repo: String,
    pub lm_model_file: String,
    pub text_tokenizer_file: String,
    pub mimi_model_file: String,
    pub voice_prompt_dir: String,
    pub static_dir: String,
    pub log_dir: String,
    pub cert_dir: String,
    pub addr: String,
    pub port: u16,
    #[serde(default = "default_true")]
    pub tls: bool,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_buffer_frames")]
    pub max_buffer_frames: usize,
    #[serde(default = "default_prefill_max_chunk_size")]
    pub prefill_max_chunk_size: usize,
    #[serde(default = "default_prefill_guard_ms")]
    pub prefill_guard_ms: u64,
    #[serde(default = "default_voice")]
    pub default_voice: String,
    #[serde(default = "default_text_prompt")]
    pub default_text_prompt: String,
    #[serde(default = "default_true")]
    pub enforce_realtime: bool,
    #[serde(default = "default_ticket_issuer_env")]
    pub ticket_issuer_env: String,
    #[serde(default)]
    pub allowed_origins: Vec<String>,
}

impl Config {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let mut config: Self = serde_json::from_str(&content)?;
        for path in [
            &mut config.lm_model_file,
            &mut config.text_tokenizer_file,
            &mut config.mimi_model_file,
            &mut config.voice_prompt_dir,
            &mut config.static_dir,
            &mut config.log_dir,
            &mut config.cert_dir,
        ] {
            *path = crate::utils::replace_env_vars(path);
        }
        if config.batch_size == 0 {
            anyhow::bail!("batch_size must be greater than zero")
        }
        if config.max_buffer_frames == 0 {
            anyhow::bail!("max_buffer_frames must be greater than zero")
        }
        if config.prefill_max_chunk_size == 0 {
            anyhow::bail!("prefill_max_chunk_size must be greater than zero")
        }
        if Duration::from_millis(config.prefill_guard_ms) >= TICK_PERIOD {
            anyhow::bail!("prefill_guard_ms must be less than 80")
        }
        if config.ticket_issuer_env.trim().is_empty() {
            anyhow::bail!("ticket_issuer_env must not be empty")
        }
        Ok(config)
    }

    fn cert_file(&self, name: &str) -> PathBuf {
        Path::new(&self.cert_dir).join(name)
    }
}

fn filename(path: &str) -> Result<String> {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("'{path}' has no valid filename"))
}

fn extract_archive(archive: &Path, parent: &Path) -> Result<()> {
    std::fs::create_dir_all(parent)?;
    let output = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(parent)
        .output()?;
    if !output.status.success() {
        anyhow::bail!(
            "failed to extract {}: {}",
            archive.display(),
            String::from_utf8_lossy(&output.stderr)
        )
    }
    Ok(())
}

/// Resolve all gated PersonaPlex artifacts through hf-hub. `HF_TOKEN` must
/// refer to an account that accepted the model license.
pub async fn download_from_hub(config: &mut Config) -> Result<()> {
    let mut api_builder = hf_hub::api::tokio::ApiBuilder::from_env().high();
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            api_builder = api_builder.with_token(Some(token));
        }
    }
    let api = api_builder.build()?;
    let repo = api.model(config.hf_repo.clone());

    for target in
        [&mut config.lm_model_file, &mut config.text_tokenizer_file, &mut config.mimi_model_file]
    {
        if !Path::new(target.as_str()).exists() {
            let remote_name = filename(target)?;
            let downloaded = repo
                .get(&remote_name)
                .await
                .with_context(|| format!("failed to download {remote_name}"))?;
            *target = downloaded.to_string_lossy().into_owned();
        }
    }

    if !Path::new(&config.voice_prompt_dir).exists() {
        let archive = repo.get("voices.tgz").await?;
        let parent = archive.parent().context("voices archive has no parent")?;
        extract_archive(&archive, parent)?;
        config.voice_prompt_dir = parent.join("voices").to_string_lossy().into_owned();
    }

    if !Path::new(&config.static_dir).exists() {
        let archive = repo.get("dist.tgz").await?;
        let parent = archive.parent().context("web archive has no parent")?;
        extract_archive(&archive, parent)?;
        config.static_dir = parent.join("dist").to_string_lossy().into_owned();
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionKey {
    lane: usize,
    generation: u64,
}

enum EngineOutput {
    Ready,
    Text(String),
    Pcm { tick_id: u64, pcm: Vec<f32> },
    Close { code: u16, reason: &'static str },
    Error(String),
}

type OutputSender = tokio::sync::mpsc::UnboundedSender<EngineOutput>;

type TicketHash = [u8; 32];

#[derive(Clone)]
struct TicketClaims {
    voice: String,
    text_prompt: String,
    sampling: moshi::personaplex::SamplingConfig,
}

struct Reservation {
    ticket_hash: TicketHash,
    claims: TicketClaims,
    expires_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TicketIssueError {
    Capacity,
    InvalidVoice,
    ServerUnavailable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TicketRedeemError {
    Invalid,
    Activation(String),
    ServerUnavailable,
}

struct TicketRegistry {
    reservations: Vec<Option<Reservation>>,
}

impl TicketRegistry {
    fn new(batch_size: usize) -> Self {
        Self { reservations: (0..batch_size).map(|_| None).collect() }
    }

    fn expire(&mut self, now: Instant) -> Vec<usize> {
        let mut expired = Vec::new();
        for (lane, reservation) in self.reservations.iter_mut().enumerate() {
            if reservation.as_ref().is_some_and(|reservation| now >= reservation.expires_at) {
                *reservation = None;
                expired.push(lane);
            }
        }
        expired
    }

    fn reserve(
        &mut self,
        active: &[bool],
        ticket_hash: TicketHash,
        claims: TicketClaims,
        now: Instant,
    ) -> std::result::Result<usize, TicketIssueError> {
        self.expire(now);
        if self
            .reservations
            .iter()
            .flatten()
            .any(|reservation| constant_time_eq(&reservation.ticket_hash, &ticket_hash))
        {
            return Err(TicketIssueError::ServerUnavailable);
        }
        let lane = self
            .reservations
            .iter()
            .zip(active)
            .position(|(reservation, active)| reservation.is_none() && !active)
            .ok_or(TicketIssueError::Capacity)?;
        self.reservations[lane] =
            Some(Reservation { ticket_hash, claims, expires_at: now + TICKET_TTL });
        Ok(lane)
    }

    fn redeem(
        &mut self,
        ticket_hash: TicketHash,
        now: Instant,
    ) -> std::result::Result<(usize, TicketClaims), TicketRedeemError> {
        let lane = self
            .reservations
            .iter()
            .position(|reservation| {
                reservation.as_ref().is_some_and(|reservation| {
                    constant_time_eq(&reservation.ticket_hash, &ticket_hash)
                })
            })
            .ok_or(TicketRedeemError::Invalid)?;
        let reservation = self.reservations[lane].take().unwrap();
        if now >= reservation.expires_at {
            return Err(TicketRedeemError::Invalid);
        }
        Ok((lane, reservation.claims))
    }

    fn reserved_count(&self) -> usize {
        self.reservations.iter().flatten().count()
    }

    fn cancel(&mut self, lane: usize) {
        if let Some(reservation) = self.reservations.get_mut(lane) {
            *reservation = None;
        }
    }
}

fn hash_ticket(ticket: &[u8]) -> TicketHash {
    Sha3_256::digest(ticket).into()
}

fn generate_ticket() -> (String, TicketHash) {
    let mut raw = [0u8; TICKET_BYTES];
    rand::rngs::OsRng.fill_bytes(&mut raw);
    (Base64UrlUnpadded::encode_string(&raw), hash_ticket(&raw))
}

fn decode_ticket(ticket: &str) -> Option<TicketHash> {
    let mut raw = [0u8; TICKET_BYTES];
    let decoded = Base64UrlUnpadded::decode(ticket, &mut raw).ok()?;
    if decoded.len() != TICKET_BYTES {
        return None;
    }
    Some(hash_ticket(&raw))
}

fn secret_hash(secret: &str) -> TicketHash {
    hash_ticket(secret.as_bytes())
}

fn constant_time_eq(left: &TicketHash, right: &TicketHash) -> bool {
    left.iter().zip(right).fold(0u8, |difference, (left, right)| difference | (left ^ right)) == 0
}

enum Command {
    Reserve {
        ticket_hash: TicketHash,
        claims: TicketClaims,
        response: tokio::sync::oneshot::Sender<std::result::Result<SystemTime, TicketIssueError>>,
    },
    Redeem {
        ticket_hash: TicketHash,
        output: OutputSender,
        response: tokio::sync::oneshot::Sender<std::result::Result<SessionKey, TicketRedeemError>>,
    },
    Audio {
        key: SessionKey,
        pcm: Vec<f32>,
    },
    Disconnect {
        key: SessionKey,
    },
}

enum SlotMode {
    Prompting(moshi::personaplex::PromptCursor),
    Live,
}

struct Slot {
    key: SessionKey,
    output: OutputSender,
    session_expires_at: Instant,
    mode: SlotMode,
    input_pcm: VecDeque<f32>,
    previous_text_token: u32,
    underflows: u64,
    dropped_frames: u64,
}

impl Slot {
    fn is_live(&self) -> bool {
        matches!(self.mode, SlotMode::Live)
    }
}

fn deadline_reached(now: Instant, deadline: Instant) -> bool {
    now >= deadline
}

#[derive(Debug, Clone, Copy)]
struct PrefillTiming {
    chunk_size: usize,
    worst: Duration,
}

fn prefill_chunk_for_budget(profile: &[PrefillTiming], budget: Duration) -> Option<usize> {
    profile.iter().rev().find(|timing| timing.worst <= budget).map(|timing| timing.chunk_size)
}

fn prefill_chunk_with_live_work(
    profile: &[PrefillTiming],
    live_worst: Duration,
    guard: Duration,
) -> Option<usize> {
    let baseline = profile.first()?.worst;
    let guarded_budget = TICK_PERIOD.saturating_sub(guard);
    profile
        .iter()
        .rev()
        .find(|timing| live_worst + timing.worst.saturating_sub(baseline) <= guarded_budget)
        .map(|timing| timing.chunk_size)
        .or_else(|| (live_worst < TICK_PERIOD).then_some(1))
}

#[derive(Debug, Clone, Copy)]
struct ClockTick {
    id: u64,
    skipped: u64,
    scheduled: Instant,
}

struct SynchronousClock {
    period: Duration,
    next_deadline: Instant,
    next_id: u64,
}

impl SynchronousClock {
    fn new(epoch: Instant, period: Duration) -> Self {
        Self { period, next_deadline: epoch + period, next_id: 0 }
    }

    fn tick_at(&mut self, now: Instant) -> ClockTick {
        let behind = now.saturating_duration_since(self.next_deadline);
        let skipped = (behind.as_nanos() / self.period.as_nanos()) as u64;
        let id = self.next_id + skipped;
        let scheduled = self.next_deadline + self.period.mul_f64(skipped as f64);
        self.next_deadline = scheduled + self.period;
        self.next_id = id + 1;
        ClockTick { id, skipped, scheduled }
    }

    fn wait(&mut self) -> ClockTick {
        let now = Instant::now();
        if now < self.next_deadline {
            std::thread::sleep(self.next_deadline - now);
        }
        self.tick_at(Instant::now())
    }
}

struct Engine {
    batch: moshi::personaplex::BatchState,
    mimi: moshi::mimi::Mimi,
    tokenizer: sentencepiece::SentencePieceProcessor,
    voices: HashMap<String, Arc<moshi::personaplex::VoicePrompt>>,
    slots: Vec<Option<Slot>>,
    tickets: TicketRegistry,
    generations: Vec<u64>,
    commands: std::sync::mpsc::Receiver<Command>,
    device: Device,
    max_buffer_samples: usize,
    idle_warmup: bool,
    prefill_profile: Vec<PrefillTiming>,
    prefill_guard: Duration,
    live_prefill_chunk_size: usize,
}

impl Engine {
    fn new(
        args: &StandaloneArgs,
        config: &Config,
        commands: std::sync::mpsc::Receiver<Command>,
    ) -> Result<Self> {
        let device = standalone::device(args.cpu)?;
        let dtype = if device.is_cuda() { candle::DType::BF16 } else { candle::DType::F32 };
        tracing::info!(?device, ?dtype, batch_size = config.batch_size, "loading PersonaPlex");
        let lm = moshi::personaplex::load_model(
            &config.lm_model_file,
            dtype,
            &device,
            Some(config.batch_size),
        )?;
        let batch = moshi::personaplex::BatchState::new(lm, config.batch_size);

        let mimi_vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[&config.mimi_model_file],
                candle::DType::F32,
                &device,
            )?
        };
        let mimi_config =
            moshi::mimi::Config::v0_1(Some(moshi::personaplex::INPUT_AUDIO_CODEBOOKS));
        let mimi = moshi::mimi::Mimi::batched(config.batch_size, mimi_config, mimi_vb)?;
        let tokenizer = sentencepiece::SentencePieceProcessor::open(&config.text_tokenizer_file)?;

        let mut voice_paths = std::fs::read_dir(&config.voice_prompt_dir)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|extension| extension == "pt"))
            .collect::<Vec<_>>();
        voice_paths.sort();
        let mut voices = HashMap::new();
        for path in voice_paths {
            let voice = Arc::new(moshi::personaplex::VoicePrompt::load(&path, dtype, &device)?);
            if let Some(filename) = path.file_name().and_then(|name| name.to_str()) {
                voices.insert(filename.to_string(), voice.clone());
            }
            if let Some(stem) = path.file_stem().and_then(|name| name.to_str()) {
                voices.insert(stem.to_string(), voice);
            }
        }
        if voices.is_empty() {
            anyhow::bail!("no .pt voices found in {}", config.voice_prompt_dir)
        }

        let slots = (0..config.batch_size).map(|_| None).collect();
        let mut engine = Self {
            batch,
            mimi,
            tokenizer,
            voices,
            slots,
            tickets: TicketRegistry::new(config.batch_size),
            generations: vec![0; config.batch_size],
            commands,
            device,
            max_buffer_samples: config.max_buffer_frames * moshi::personaplex::FRAME_SIZE,
            idle_warmup: false,
            prefill_profile: Vec::new(),
            prefill_guard: Duration::from_millis(config.prefill_guard_ms),
            live_prefill_chunk_size: 1,
        };
        let timings = engine.warmup_full_batch()?;
        let fastest = timings.iter().copied().min().context("warm-up produced no timings")?;
        let slowest = timings.iter().copied().max().context("warm-up produced no timings")?;
        tracing::info!(
            fastest_ms = fastest.as_secs_f64() * 1000.,
            slowest_ms = slowest.as_secs_f64() * 1000.,
            batch_size = config.batch_size,
            "PersonaPlex full-batch warm-up complete"
        );
        if config.enforce_realtime && slowest >= TICK_PERIOD {
            anyhow::bail!(
                "full-batch warm-up exceeded the 80ms deadline ({:.2}ms for batch size {})",
                slowest.as_secs_f64() * 1000.,
                config.batch_size
            )
        }
        engine.prefill_profile = engine.benchmark_prefill(config.prefill_max_chunk_size)?;
        if engine.prefill_profile.is_empty() {
            anyhow::bail!("PersonaPlex prefill benchmark produced no timings")
        }
        engine.live_prefill_chunk_size =
            prefill_chunk_with_live_work(&engine.prefill_profile, slowest, engine.prefill_guard)
                .context("no PersonaPlex prefill chunk fits with live work")?;
        tracing::info!(
            chunk_size = engine.live_prefill_chunk_size,
            "selected PersonaPlex live-prefill chunk"
        );
        Ok(engine)
    }

    /// Exercise the exact live path at configured batch size before the
    /// service accepts clients. This catches OOMs, checkpoint mismatches, and
    /// GPUs that cannot sustain the global 80 ms deadline.
    fn warmup_step(&mut self) -> Result<()> {
        let batch_size = self.slots.len();
        let pcm = Tensor::zeros(
            (batch_size, 1, moshi::personaplex::FRAME_SIZE),
            candle::DType::F32,
            &self.device,
        )?;
        let all_active = vec![true; batch_size];
        let mask = moshi::StreamMask::new(all_active, &self.device)?;
        let encoded = self.mimi.encode_step(&pcm.into(), &mask)?;
        let mut inputs =
            vec![
                Some(moshi::personaplex::StepInput::live(moshi::personaplex::SILENCE_TOKENS,));
                batch_size
            ];
        if let Some(tokens) = encoded.as_option() {
            let (_, codebooks, frames) = tokens.dims3()?;
            if codebooks != moshi::personaplex::INPUT_AUDIO_CODEBOOKS || frames != 1 {
                anyhow::bail!("warm-up produced unexpected Mimi shape {:?}", tokens.shape())
            }
            let tokens = tokens.to_device(&Device::Cpu)?.to_vec3::<u32>()?;
            for (lane, lane_tokens) in tokens.iter().enumerate() {
                let user_audio = lane_tokens
                    .iter()
                    .map(|codebook| codebook[0])
                    .collect::<Vec<_>>()
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("invalid warm-up Mimi codebook count"))?;
                inputs[lane] = Some(moshi::personaplex::StepInput::live(user_audio));
            }
        }

        let outputs = self.batch.step(&inputs)?;
        let mut decode_tokens =
            vec![0u32; batch_size * moshi::personaplex::GENERATED_AUDIO_CODEBOOKS];
        for (lane, output) in outputs.iter().enumerate() {
            let audio = output
                .as_ref()
                .map(|output| {
                    output.audio_tokens[..moshi::personaplex::GENERATED_AUDIO_CODEBOOKS]
                        .try_into()
                        .expect("fixed PersonaPlex audio codebook count")
                })
                .unwrap_or(moshi::personaplex::SILENCE_TOKENS);
            let offset = lane * moshi::personaplex::GENERATED_AUDIO_CODEBOOKS;
            decode_tokens[offset..offset + moshi::personaplex::GENERATED_AUDIO_CODEBOOKS]
                .copy_from_slice(&audio);
        }
        let decode_tokens = Tensor::from_vec(
            decode_tokens,
            (batch_size, moshi::personaplex::GENERATED_AUDIO_CODEBOOKS, 1),
            &self.device,
        )?;
        self.mimi.decode_step(&decode_tokens.into(), &mask)?;
        Ok(())
    }

    fn warmup_full_batch(&mut self) -> Result<Vec<Duration>> {
        let sampling = moshi::personaplex::SamplingConfig::default();
        for lane in 0..self.slots.len() {
            self.batch.activate_lane(lane, &sampling)?;
        }
        let result = (|| {
            self.device.synchronize()?;
            let mut timings = Vec::with_capacity(WARMUP_MEASURE_STEPS);
            for step in 0..WARMUP_DISCARD_STEPS + WARMUP_MEASURE_STEPS {
                let started = Instant::now();
                self.warmup_step()?;
                self.device.synchronize()?;
                if step >= WARMUP_DISCARD_STEPS {
                    timings.push(started.elapsed());
                }
            }
            Ok(timings)
        })();

        for lane in 0..self.slots.len() {
            self.batch.deactivate_lane(lane)?;
        }
        self.mimi.reset_state();
        result
    }

    /// Measure sequence-prefill kernels on the actual configured GPU and
    /// fixed batch size. Runtime scheduling only selects chunks whose measured
    /// worst case fits before the next global 80 ms boundary.
    fn benchmark_prefill(&mut self, max_chunk_size: usize) -> Result<Vec<PrefillTiming>> {
        let voice =
            self.voices.values().next().context("no PersonaPlex voice for prefill")?.clone();
        let sampling = moshi::personaplex::SamplingConfig::default();
        let mut chunk_sizes = Vec::new();
        let mut chunk_size = 1usize;
        loop {
            chunk_sizes.push(chunk_size);
            if chunk_size == max_chunk_size {
                break;
            }
            chunk_size = (chunk_size.saturating_mul(2)).min(max_chunk_size);
        }

        let mut profile = Vec::new();
        for chunk_size in chunk_sizes {
            let mut timings = Vec::with_capacity(PREFILL_MEASURE_STEPS);
            for _ in 0..PREFILL_MEASURE_STEPS {
                self.batch.activate_lane(0, &sampling)?;
                let result = (|| {
                    let mut inputs = Vec::with_capacity(chunk_size);
                    for position in 0..chunk_size {
                        let input = if position < voice.frames() {
                            moshi::personaplex::StepInput::voice_embedding(
                                voice.embedding(position)?,
                            )
                        } else {
                            moshi::personaplex::StepInput::prompt_silence()
                        };
                        inputs.push(input);
                    }
                    self.device.synchronize()?;
                    let started = Instant::now();
                    let advanced = self.batch.prefill_lane(0, &inputs)?;
                    self.device.synchronize()?;
                    if advanced != chunk_size {
                        anyhow::bail!(
                            "prefill benchmark advanced {advanced} positions for chunk {chunk_size}"
                        )
                    }
                    Ok(started.elapsed())
                })();
                self.batch.deactivate_lane(0)?;
                timings.push(result?);
            }
            let fastest = timings.iter().copied().min().context("missing prefill timing")?;
            let worst = timings.iter().copied().max().context("missing prefill timing")?;
            tracing::info!(
                chunk_size,
                fastest_ms = fastest.as_secs_f64() * 1000.,
                worst_ms = worst.as_secs_f64() * 1000.,
                "PersonaPlex sequence-prefill benchmark"
            );
            profile.push(PrefillTiming { chunk_size, worst });
            if worst + self.prefill_guard >= TICK_PERIOD {
                break;
            }
        }
        Ok(profile)
    }

    fn start_idle_warmup(&mut self) -> Result<()> {
        if self.idle_warmup {
            return Ok(());
        }
        let sampling = moshi::personaplex::SamplingConfig::default();
        for lane in 0..self.slots.len() {
            self.batch.activate_lane(lane, &sampling)?;
        }
        self.mimi.reset_state();
        self.idle_warmup = true;
        tracing::debug!("started reserved-ticket GPU warm-up");
        Ok(())
    }

    fn stop_idle_warmup(&mut self) -> Result<()> {
        if !self.idle_warmup {
            return Ok(());
        }
        for lane in 0..self.slots.len() {
            self.batch.deactivate_lane(lane)?;
        }
        self.mimi.reset_state();
        self.idle_warmup = false;
        tracing::debug!("stopped reserved-ticket GPU warm-up");
        Ok(())
    }

    fn run_idle_warmup(&mut self) -> Result<()> {
        self.start_idle_warmup()?;
        self.warmup_step()
    }

    fn wrap_system_prompt(prompt: &str) -> String {
        let prompt = prompt.trim();
        if prompt.starts_with("<system>") && prompt.ends_with("<system>") {
            prompt.to_string()
        } else {
            format!("<system> {prompt} <system>")
        }
    }

    fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        let prompt = Self::wrap_system_prompt(prompt);
        Ok(self.tokenizer.encode(&prompt)?.into_iter().map(|piece| piece.id).collect())
    }

    fn release_lane(&mut self, lane: usize) {
        if self.slots.get(lane).and_then(Option::as_ref).is_none() {
            return;
        }
        if let Err(error) = self.batch.deactivate_lane(lane) {
            tracing::error!(lane, ?error, "failed to reset LM lane");
        }
        if let Err(error) = self.mimi.reset_batch_idx(lane, self.slots.len()) {
            tracing::error!(lane, ?error, "failed to reset Mimi lane");
        }
        self.slots[lane] = None;
    }

    fn activate_reserved(
        &mut self,
        lane: usize,
        claims: TicketClaims,
        output: OutputSender,
    ) -> std::result::Result<SessionKey, TicketRedeemError> {
        if self.slots.get(lane).is_none_or(Option::is_some) {
            return Err(TicketRedeemError::Activation(
                "reserved PersonaPlex lane is unavailable".to_string(),
            ));
        }
        self.stop_idle_warmup()
            .map_err(|error| TicketRedeemError::Activation(error.to_string()))?;
        let voice = self.voices.get(&claims.voice).cloned().ok_or_else(|| {
            TicketRedeemError::Activation(format!("unknown voice '{}'", claims.voice))
        })?;
        let text_tokens = self
            .encode_prompt(&claims.text_prompt)
            .map_err(|error| TicketRedeemError::Activation(error.to_string()))?;
        self.batch
            .activate_lane(lane, &claims.sampling)
            .map_err(|error| TicketRedeemError::Activation(error.to_string()))?;
        self.mimi
            .reset_batch_idx(lane, self.slots.len())
            .map_err(|error| TicketRedeemError::Activation(error.to_string()))?;
        self.generations[lane] = self.generations[lane].wrapping_add(1).max(1);
        let key = SessionKey { lane, generation: self.generations[lane] };
        self.slots[lane] = Some(Slot {
            key,
            output,
            session_expires_at: Instant::now() + SESSION_DURATION,
            mode: SlotMode::Prompting(moshi::personaplex::PromptCursor::new(voice, text_tokens)),
            input_pcm: VecDeque::new(),
            previous_text_token: moshi::personaplex::TEXT_INITIAL_TOKEN,
            underflows: 0,
            dropped_frames: 0,
        });
        tracing::info!(lane, generation = key.generation, "joined PersonaPlex batch");
        Ok(key)
    }

    fn command_matches(&self, key: SessionKey) -> bool {
        self.slots.get(key.lane).and_then(Option::as_ref).is_some_and(|slot| slot.key == key)
    }

    fn handle_command(&mut self, command: Command) {
        match command {
            Command::Reserve { ticket_hash, claims, response } => {
                let issued_at_wall = SystemTime::now();
                let issued_at = Instant::now();
                let result = if self.voices.contains_key(&claims.voice) {
                    let active = self.slots.iter().map(Option::is_some).collect::<Vec<_>>();
                    match self.tickets.reserve(&active, ticket_hash, claims, issued_at) {
                        Ok(lane) => {
                            tracing::info!(lane, "reserved PersonaPlex batch lane");
                            if self.slots.iter().all(Option::is_none) && !self.idle_warmup {
                                if let Err(error) = self.run_idle_warmup() {
                                    tracing::error!(?error, "failed to warm GPU for reservation");
                                    self.tickets.cancel(lane);
                                    Err(TicketIssueError::ServerUnavailable)
                                } else {
                                    Ok(issued_at_wall + TICKET_TTL)
                                }
                            } else {
                                Ok(issued_at_wall + TICKET_TTL)
                            }
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    Err(TicketIssueError::InvalidVoice)
                };
                let _ = response.send(result);
            }
            Command::Redeem { ticket_hash, output, response } => {
                let result = self
                    .tickets
                    .redeem(ticket_hash, Instant::now())
                    .and_then(|(lane, claims)| self.activate_reserved(lane, claims, output));
                let _ = response.send(result);
            }
            Command::Disconnect { key } => {
                if self.command_matches(key) {
                    tracing::info!(lane = key.lane, generation = key.generation, "disconnect");
                    self.release_lane(key.lane);
                }
            }
            Command::Audio { key, pcm } => {
                if !self.command_matches(key) {
                    return;
                }
                let slot = self.slots[key.lane].as_mut().unwrap();
                if !slot.is_live() {
                    return;
                }
                slot.input_pcm.extend(pcm);
                while slot.input_pcm.len() > self.max_buffer_samples {
                    let to_drop = moshi::personaplex::FRAME_SIZE.min(slot.input_pcm.len());
                    slot.input_pcm.drain(..to_drop);
                    slot.dropped_frames += 1;
                }
            }
        }
    }

    fn drain_commands(&mut self) {
        let now = Instant::now();
        for lane in self.tickets.expire(now) {
            tracing::info!(lane, "expired PersonaPlex batch reservation");
        }
        let expired_sessions = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(lane, slot)| {
                slot.as_ref()
                    .filter(|slot| deadline_reached(now, slot.session_expires_at))
                    .map(|_| lane)
            })
            .collect::<Vec<_>>();
        for lane in expired_sessions {
            if let Some(slot) = self.slots[lane].as_ref() {
                let _ = slot.output.send(EngineOutput::Close {
                    code: SESSION_EXPIRED_CLOSE_CODE,
                    reason: "PersonaPlex session expired",
                });
                tracing::info!(
                    lane,
                    generation = slot.key.generation,
                    "PersonaPlex session reached its five-minute limit"
                );
            }
            self.release_lane(lane);
        }
        while let Ok(command) = self.commands.try_recv() {
            self.handle_command(command);
        }
        let closed = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(lane, slot)| {
                slot.as_ref().and_then(|slot| slot.output.is_closed().then_some(lane))
            })
            .collect::<Vec<_>>();
        for lane in closed {
            self.release_lane(lane);
        }
    }

    fn live_pcm(&mut self, lane: usize, batch_pcm: &mut [f32]) {
        let slot = self.slots[lane].as_mut().unwrap();
        let target = &mut batch_pcm
            [lane * moshi::personaplex::FRAME_SIZE..(lane + 1) * moshi::personaplex::FRAME_SIZE];
        let available = slot.input_pcm.len().min(moshi::personaplex::FRAME_SIZE);
        for value in target.iter_mut().take(available) {
            *value = slot.input_pcm.pop_front().unwrap();
        }
        if available < moshi::personaplex::FRAME_SIZE {
            slot.underflows += 1;
        }
    }

    fn decode_text(
        tokenizer: &sentencepiece::SentencePieceProcessor,
        previous: u32,
        token: u32,
    ) -> Option<String> {
        if matches!(
            token,
            moshi::personaplex::TEXT_INITIAL_TOKEN | moshi::personaplex::TEXT_PAD_TOKEN | 0
        ) {
            return None;
        }
        if previous == moshi::personaplex::TEXT_INITIAL_TOKEN {
            tokenizer.decode_piece_ids(&[token]).ok()
        } else {
            let previous_text = tokenizer.decode_piece_ids(&[previous]).ok()?;
            let combined = tokenizer.decode_piece_ids(&[previous, token]).ok()?;
            Some(combined.strip_prefix(&previous_text).unwrap_or("").to_string())
        }
    }

    fn take_prompt_chunks(
        &mut self,
        chunk_size: usize,
    ) -> Result<Vec<(usize, moshi::personaplex::PromptChunk)>> {
        let prompting_lanes = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(lane, slot)| {
                slot.as_ref()
                    .is_some_and(|slot| matches!(&slot.mode, SlotMode::Prompting(_)))
                    .then_some(lane)
            })
            .collect::<Vec<_>>();
        let mut chunks = Vec::with_capacity(prompting_lanes.len());
        for lane in prompting_lanes {
            let chunk = {
                let slot = self.slots[lane].as_mut().expect("prompting lane disappeared");
                let SlotMode::Prompting(cursor) = &mut slot.mode else {
                    unreachable!("selected a non-prompting lane")
                };
                cursor.next_chunk(chunk_size)?
            };
            if chunk.inputs.is_empty() {
                let slot = self.slots[lane].as_mut().expect("prompting lane disappeared");
                slot.mode = SlotMode::Live;
                let _ = slot.output.send(EngineOutput::Ready);
                tracing::info!(
                    lane,
                    generation = slot.key.generation,
                    "PersonaPlex prompt prefill complete"
                );
            } else {
                chunks.push((lane, chunk));
            }
        }
        Ok(chunks)
    }

    fn run_tick(&mut self, tick_id: u64, deadline: Instant) -> Result<()> {
        self.drain_commands();
        if self.slots.iter().all(Option::is_none) {
            if self.tickets.reserved_count() > 0 {
                self.run_idle_warmup()?;
            } else {
                self.stop_idle_warmup()?;
            }
            return Ok(());
        }

        let batch_size = self.slots.len();
        let mut inputs = vec![None; batch_size];
        let mut live_mask = vec![false; batch_size];
        let mut batch_pcm = vec![0f32; batch_size * moshi::personaplex::FRAME_SIZE];

        for (lane, is_live) in live_mask.iter_mut().enumerate() {
            let Some(slot) = self.slots[lane].as_ref() else { continue };
            if slot.is_live() {
                *is_live = true;
            }
        }

        for (lane, is_live) in live_mask.iter().copied().enumerate() {
            if is_live {
                self.live_pcm(lane, &mut batch_pcm);
            }
        }

        let has_live = live_mask.iter().any(|active| *active);
        if has_live {
            let pcm = Tensor::from_vec(
                batch_pcm,
                (batch_size, 1, moshi::personaplex::FRAME_SIZE),
                &self.device,
            )?;
            let mask = moshi::StreamMask::new(live_mask.clone(), &self.device)?;
            let encoded = self.mimi.encode_step(&pcm.into(), &mask)?;
            if let Some(tokens) = encoded.as_option() {
                let (_, codebooks, steps) = tokens.dims3()?;
                if codebooks != moshi::personaplex::INPUT_AUDIO_CODEBOOKS || steps != 1 {
                    anyhow::bail!(
                        "one 80ms tick produced unexpected Mimi shape {:?}",
                        tokens.shape()
                    )
                }
                let tokens = tokens.to_device(&Device::Cpu)?.to_vec3::<u32>()?;
                for lane in 0..batch_size {
                    if !live_mask[lane] {
                        continue;
                    }
                    let user_audio: [u32; moshi::personaplex::INPUT_AUDIO_CODEBOOKS] = tokens[lane]
                        .iter()
                        .map(|codebook| codebook[0])
                        .collect::<Vec<_>>()
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("invalid Mimi codebook count"))?;
                    inputs[lane] = Some(moshi::personaplex::StepInput::live(user_audio));
                }
            }
        }

        let prompt_chunk_size = if has_live {
            Some(self.live_prefill_chunk_size)
        } else {
            let available = deadline.saturating_duration_since(Instant::now());
            let budget = available.saturating_sub(self.prefill_guard);
            prefill_chunk_for_budget(&self.prefill_profile, budget)
        };
        let prompt_chunks = match prompt_chunk_size {
            Some(chunk_size) => self.take_prompt_chunks(chunk_size)?,
            None => Vec::new(),
        };
        let prefills = prompt_chunks
            .iter()
            .map(|(lane, chunk)| (*lane, chunk.inputs.as_slice()))
            .collect::<Vec<_>>();
        let (outputs, advanced) = self.batch.step_with_prefill(&inputs, &prefills)?;
        for (lane, chunk) in &prompt_chunks {
            if advanced[*lane] != chunk.inputs.len() {
                anyhow::bail!(
                    "prompt lane {lane} advanced {} model positions for {} inputs",
                    advanced[*lane],
                    chunk.inputs.len()
                )
            }
            if chunk.apply_voice_cache_after {
                let cache = {
                    let slot = self.slots[*lane].as_ref().expect("prompting lane disappeared");
                    let SlotMode::Prompting(cursor) = &slot.mode else {
                        unreachable!("prompting lane changed during prefill")
                    };
                    *cursor.voice_cache()
                };
                self.batch.set_voice_cache(*lane, &cache)?;
            }
        }

        let mut decode_mask = vec![false; batch_size];
        let mut decode_tokens =
            vec![0u32; batch_size * moshi::personaplex::GENERATED_AUDIO_CODEBOOKS];
        for lane in 0..batch_size {
            let Some(output) = outputs[lane].as_ref() else { continue };
            let Some(slot) = self.slots[lane].as_mut() else { continue };
            if !slot.is_live() {
                continue;
            }
            if let Some(text) =
                Self::decode_text(&self.tokenizer, slot.previous_text_token, output.text_token)
            {
                let _ = slot.output.send(EngineOutput::Text(text));
            }
            slot.previous_text_token = output.text_token;
            for (codebook, &token) in output.audio_tokens
                [..moshi::personaplex::GENERATED_AUDIO_CODEBOOKS]
                .iter()
                .enumerate()
            {
                if token >= moshi::personaplex::AUDIO_CARD {
                    anyhow::bail!("invalid generated audio token {token} in lane {lane}")
                }
                decode_tokens[lane * moshi::personaplex::GENERATED_AUDIO_CODEBOOKS + codebook] =
                    token;
            }
            decode_mask[lane] = true;
        }

        if decode_mask.iter().any(|active| *active) {
            let tokens = Tensor::from_vec(
                decode_tokens,
                (batch_size, moshi::personaplex::GENERATED_AUDIO_CODEBOOKS, 1),
                &self.device,
            )?;
            let mask = moshi::StreamMask::new(decode_mask.clone(), &self.device)?;
            let decoded = self.mimi.decode_step(&tokens.into(), &mask)?;
            if let Some(pcm) = decoded.as_option() {
                let pcm = pcm.to_device(&Device::Cpu)?.to_vec3::<f32>()?;
                for lane in 0..batch_size {
                    if decode_mask[lane] {
                        if let Some(slot) = self.slots[lane].as_ref() {
                            let _ = slot
                                .output
                                .send(EngineOutput::Pcm { tick_id, pcm: pcm[lane][0].clone() });
                        }
                    }
                }
            }
        }
        self.device.synchronize()?;
        if has_live
            && !prompt_chunks.is_empty()
            && deadline_reached(Instant::now(), deadline)
            && self.live_prefill_chunk_size > 1
        {
            self.live_prefill_chunk_size /= 2;
            tracing::warn!(
                chunk_size = self.live_prefill_chunk_size,
                "reduced PersonaPlex live-prefill chunk after deadline miss"
            );
        }
        Ok(())
    }

    fn fail_all(&self, message: String) {
        for slot in self.slots.iter().flatten() {
            let _ = slot.output.send(EngineOutput::Error(message.clone()));
        }
    }

    fn run(mut self) {
        let mut clock = SynchronousClock::new(Instant::now(), TICK_PERIOD);
        loop {
            let tick = clock.wait();
            let started = Instant::now();
            if let Err(error) = self.run_tick(tick.id, tick.scheduled + TICK_PERIOD) {
                tracing::error!(tick_id = tick.id, ?error, "PersonaPlex batch tick failed");
                self.fail_all(error.to_string());
                for lane in 0..self.slots.len() {
                    self.release_lane(lane);
                }
            }
            if let Err(error) = self.device.synchronize() {
                tracing::error!(?error, "failed to synchronize PersonaPlex device");
            }
            let elapsed = started.elapsed();
            if tick.skipped > 0 || elapsed >= TICK_PERIOD {
                tracing::warn!(
                    tick_id = tick.id,
                    skipped = tick.skipped,
                    scheduled_late_ms =
                        started.duration_since(tick.scheduled).as_secs_f64() * 1000.,
                    elapsed_ms = elapsed.as_secs_f64() * 1000.,
                    "PersonaPlex real-time deadline miss"
                );
            }
        }
    }
}

#[derive(Clone)]
struct Service {
    commands: std::sync::mpsc::Sender<Command>,
    default_voice: String,
    default_text_prompt: String,
    issuer_key_hash: TicketHash,
    allowed_origins: Arc<[String]>,
}

impl Service {
    fn new(args: &StandaloneArgs, config: &Config) -> Result<Self> {
        let issuer_key = std::env::var(&config.ticket_issuer_env).with_context(|| {
            format!("{} must contain the PersonaPlex ticket issuer key", config.ticket_issuer_env)
        })?;
        if issuer_key.len() < TICKET_BYTES {
            anyhow::bail!("{} must contain at least 32 bytes", config.ticket_issuer_env)
        }
        let (commands, receiver) = std::sync::mpsc::channel();
        let engine = Engine::new(args, config, receiver)?;
        let thread = std::thread::Builder::new().name("personaplex-80ms-clock".into());
        thread.spawn(move || engine.run())?;
        Ok(Self {
            commands,
            default_voice: config.default_voice.clone(),
            default_text_prompt: config.default_text_prompt.clone(),
            issuer_key_hash: secret_hash(&issuer_key),
            allowed_origins: config.allowed_origins.clone().into(),
        })
    }

    fn issuer_authorized(&self, headers: &HeaderMap) -> bool {
        let Some(candidate) = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
        else {
            return false;
        };
        constant_time_eq(&self.issuer_key_hash, &secret_hash(candidate))
    }

    fn origin_allowed(&self, headers: &HeaderMap) -> bool {
        if self.allowed_origins.is_empty() {
            return true;
        }
        headers
            .get(header::ORIGIN)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|origin| self.allowed_origins.iter().any(|allowed| allowed == origin))
    }

    async fn issue_ticket(
        &self,
        claims: TicketClaims,
    ) -> std::result::Result<(String, SystemTime), TicketIssueError> {
        let (ticket, ticket_hash) = generate_ticket();
        let (response, receiver) = tokio::sync::oneshot::channel();
        self.commands
            .send(Command::Reserve { ticket_hash, claims, response })
            .map_err(|_| TicketIssueError::ServerUnavailable)?;
        let expires_at = receiver.await.map_err(|_| TicketIssueError::ServerUnavailable)??;
        Ok((ticket, expires_at))
    }

    async fn redeem_ticket(
        &self,
        ticket_hash: TicketHash,
        output: OutputSender,
    ) -> std::result::Result<SessionKey, TicketRedeemError> {
        let (response, receiver) = tokio::sync::oneshot::channel();
        self.commands
            .send(Command::Redeem { ticket_hash, output, response })
            .map_err(|_| TicketRedeemError::ServerUnavailable)?;
        receiver.await.map_err(|_| TicketRedeemError::ServerUnavailable)?
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
struct TicketRequest {
    voice: Option<String>,
    text_prompt: Option<String>,
    text_temperature: Option<f64>,
    text_topk: Option<usize>,
    audio_temperature: Option<f64>,
    audio_topk: Option<usize>,
    text_seed: Option<u64>,
    audio_seed: Option<u64>,
    seed: Option<u64>,
}

impl TicketRequest {
    fn sampling(&self) -> moshi::personaplex::SamplingConfig {
        use rand::Rng;
        let fallback = self.seed.unwrap_or_else(|| rand::thread_rng().gen());
        moshi::personaplex::SamplingConfig {
            text_seed: self.text_seed.unwrap_or(fallback),
            audio_seed: self.audio_seed.unwrap_or(fallback),
            text_temperature: self.text_temperature.unwrap_or(0.7),
            audio_temperature: self.audio_temperature.unwrap_or(0.8),
            text_top_k: self.text_topk.unwrap_or(25),
            audio_top_k: self.audio_topk.unwrap_or(250),
        }
    }

    fn into_claims(self, service: &Service) -> std::result::Result<TicketClaims, &'static str> {
        let voice = self.voice.clone().unwrap_or_else(|| service.default_voice.clone());
        let text_prompt = self
            .text_prompt
            .clone()
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| service.default_text_prompt.clone());
        if voice.len() > 128 {
            return Err("voice is too long");
        }
        if text_prompt.len() > 4096 {
            return Err("text_prompt is too long");
        }
        if self.text_topk == Some(0) || self.audio_topk == Some(0) {
            return Err("top-k values must be greater than zero");
        }
        for temperature in [self.text_temperature, self.audio_temperature].into_iter().flatten() {
            if !(0.01..=5.0).contains(&temperature) {
                return Err("temperatures must be between 0.01 and 5.0");
            }
        }
        let sampling = self.sampling();
        Ok(TicketClaims { voice, text_prompt, sampling })
    }
}

#[derive(serde::Serialize)]
struct TicketResponse {
    ticket: String,
    connect_expires_at_unix_ms: u128,
    connect_expires_in_seconds: u64,
    session_duration_seconds: u64,
}

#[derive(serde::Serialize)]
struct ApiError {
    error: &'static str,
}

fn api_error(status: StatusCode, error: &'static str) -> Response {
    (status, [(header::CACHE_CONTROL, "no-store")], Json(ApiError { error })).into_response()
}

async fn ticket_handler(
    axum::extract::State(service): axum::extract::State<Arc<Service>>,
    headers: HeaderMap,
    Json(request): Json<TicketRequest>,
) -> Response {
    if !service.issuer_authorized(&headers) {
        return api_error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let claims = match request.into_claims(&service) {
        Ok(claims) => claims,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, error),
    };
    match service.issue_ticket(claims).await {
        Ok((ticket, expires_at)) => {
            let connect_expires_at_unix_ms =
                expires_at.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
            (
                StatusCode::CREATED,
                [(header::CACHE_CONTROL, "no-store")],
                Json(TicketResponse {
                    ticket,
                    connect_expires_at_unix_ms,
                    connect_expires_in_seconds: TICKET_TTL.as_secs(),
                    session_duration_seconds: SESSION_DURATION.as_secs(),
                }),
            )
                .into_response()
        }
        Err(TicketIssueError::Capacity) => {
            api_error(StatusCode::TOO_MANY_REQUESTS, "no PersonaPlex capacity")
        }
        Err(TicketIssueError::InvalidVoice) => api_error(StatusCode::BAD_REQUEST, "unknown voice"),
        Err(TicketIssueError::ServerUnavailable) => {
            api_error(StatusCode::SERVICE_UNAVAILABLE, "PersonaPlex is unavailable")
        }
    }
}

#[derive(serde::Deserialize)]
struct TicketQuery {
    ticket: String,
}

async fn output_loop(
    mut output: tokio::sync::mpsc::UnboundedReceiver<EngineOutput>,
    mut sender: stream_both::MsgSender,
) -> Result<()> {
    while let Some(event) = output.recv().await {
        match event {
            EngineOutput::Ready => sender.send_ready().await?,
            EngineOutput::Text(text) => sender.send_text(text).await?,
            EngineOutput::Pcm { tick_id, pcm } => {
                tracing::trace!(tick_id, samples = pcm.len(), "sending PersonaPlex audio");
                sender.send_pcm(pcm).await?;
            }
            EngineOutput::Close { code, reason } => {
                sender.send_close(code, reason).await?;
                break;
            }
            EngineOutput::Error(message) => {
                tracing::error!(%message, "PersonaPlex session error");
                sender.send_close(MODEL_FAILURE_CLOSE_CODE, "PersonaPlex session failed").await?;
                break;
            }
        }
    }
    Ok(())
}

async fn handle_socket(
    socket: ws::WebSocket,
    service: Arc<Service>,
    key: SessionKey,
    output_rx: tokio::sync::mpsc::UnboundedReceiver<EngineOutput>,
) -> Result<()> {
    let (sender, receiver) = socket.split();
    let sender = stream_both::MsgSender::new(sender)?;
    let (pcm_tx, pcm_rx) = std::sync::mpsc::channel();
    let (mut recv_socket, mut recv_decode) = stream_both::spawn_recv_loops(receiver, pcm_tx)?;
    let command_tx = service.commands.clone();
    let mut forward_pcm = tokio::task::spawn_blocking(move || {
        while let Ok(pcm) = pcm_rx.recv() {
            if command_tx.send(Command::Audio { key, pcm }).is_err() {
                break;
            }
        }
    });
    let mut send_output = tokio::spawn(output_loop(output_rx, sender));

    tokio::select! {
        result = &mut recv_socket => tracing::debug!(?result, "PersonaPlex websocket receiver ended"),
        result = &mut recv_decode => tracing::debug!(?result, "PersonaPlex Opus decoder ended"),
        result = &mut forward_pcm => tracing::debug!(?result, "PersonaPlex PCM forwarder ended"),
        result = &mut send_output => tracing::debug!(?result, "PersonaPlex sender ended"),
    }
    recv_socket.abort();
    recv_decode.abort();
    forward_pcm.abort();
    send_output.abort();
    let _ = service.commands.send(Command::Disconnect { key });
    Ok(())
}

async fn stream_handler(
    ws: ws::WebSocketUpgrade,
    axum::extract::State(service): axum::extract::State<Arc<Service>>,
    axum::extract::Query(query): axum::extract::Query<TicketQuery>,
    headers: HeaderMap,
) -> Response {
    if !service.origin_allowed(&headers) {
        return api_error(StatusCode::FORBIDDEN, "origin is not allowed");
    }
    let Some(ticket_hash) = decode_ticket(&query.ticket) else {
        return api_error(StatusCode::UNAUTHORIZED, "invalid or expired ticket");
    };
    let (output_tx, output_rx) = tokio::sync::mpsc::unbounded_channel();
    let key = match service.redeem_ticket(ticket_hash, output_tx).await {
        Ok(key) => key,
        Err(TicketRedeemError::Invalid) => {
            return api_error(StatusCode::UNAUTHORIZED, "invalid or expired ticket")
        }
        Err(TicketRedeemError::Activation(error)) => {
            tracing::error!(%error, "failed to activate PersonaPlex ticket");
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "PersonaPlex is unavailable");
        }
        Err(TicketRedeemError::ServerUnavailable) => {
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "PersonaPlex is unavailable")
        }
    };
    ws.on_upgrade(move |socket| async move {
        if let Err(error) = handle_socket(socket, service, key, output_rx).await {
            tracing::error!(?error, "PersonaPlex websocket failed");
        }
    })
    .into_response()
}

pub async fn run(args: &StandaloneArgs, config: &Config) -> Result<()> {
    let address = format!("{}:{}", config.addr, config.port).parse()?;
    let service = Arc::new(Service::new(args, config)?);
    let trace_layer = tower_http::trace::TraceLayer::new_for_http().make_span_with(
        |request: &axum::http::Request<axum::body::Body>| {
            tracing::debug_span!(
                "http_request",
                method = %request.method(),
                path = %request.uri().path()
            )
        },
    );
    let app = axum::Router::new()
        .route("/api/session-tickets", axum::routing::post(ticket_handler))
        .route("/api/chat", axum::routing::get(stream_handler))
        .fallback_service(
            tower_http::services::ServeDir::new(&config.static_dir)
                .append_index_html_on_directories(true),
        )
        .layer(tower::ServiceBuilder::new().layer(trace_layer))
        .with_state(service);
    let make_service = app.into_make_service_with_connect_info::<std::net::SocketAddr>();
    tracing::info!(%address, tls = config.tls, batch_size = config.batch_size, "PersonaPlex listening");
    if config.tls {
        std::fs::create_dir_all(&config.cert_dir)?;
        let cert = config.cert_file("cert.pem");
        let key = config.cert_file("key.pem");
        if !cert.exists() || !key.exists() {
            let rcgen::CertifiedKey { cert: generated, key_pair } =
                rcgen::generate_simple_self_signed(vec!["localhost".to_string()])?;
            std::fs::write(&cert, generated.pem())?;
            std::fs::write(&key, key_pair.serialize_pem())?;
        }
        let tls = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
        axum_server::bind_rustls(address, tls).serve(make_service).await?;
    } else {
        axum_server::bind(address).serve(make_service).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claims() -> TicketClaims {
        TicketClaims {
            voice: "NATF0".to_string(),
            text_prompt: "be helpful".to_string(),
            sampling: moshi::personaplex::SamplingConfig::default(),
        }
    }

    #[test]
    fn clock_starts_after_one_period_and_skips_missed_deadlines() {
        let epoch = Instant::now();
        let mut clock = SynchronousClock::new(epoch, TICK_PERIOD);
        assert_eq!(clock.next_deadline, epoch + TICK_PERIOD);

        let first = clock.tick_at(epoch + TICK_PERIOD);
        assert_eq!(first.id, 0);
        assert_eq!(first.skipped, 0);
        assert_eq!(clock.next_deadline, epoch + TICK_PERIOD * 2);

        let late = clock.tick_at(epoch + TICK_PERIOD * 4 + Duration::from_millis(1));
        assert_eq!(late.id, 3);
        assert_eq!(late.skipped, 2);
        assert_eq!(clock.next_deadline, epoch + TICK_PERIOD * 5);
    }

    #[test]
    fn prefill_scheduler_chooses_largest_measured_chunk_that_fits() {
        let profile = [
            PrefillTiming { chunk_size: 1, worst: Duration::from_millis(7) },
            PrefillTiming { chunk_size: 2, worst: Duration::from_millis(11) },
            PrefillTiming { chunk_size: 4, worst: Duration::from_millis(19) },
            PrefillTiming { chunk_size: 8, worst: Duration::from_millis(34) },
        ];
        assert_eq!(prefill_chunk_for_budget(&profile, Duration::from_millis(6)), None);
        assert_eq!(prefill_chunk_for_budget(&profile, Duration::from_millis(7)), Some(1));
        assert_eq!(prefill_chunk_for_budget(&profile, Duration::from_millis(20)), Some(4));
        assert_eq!(prefill_chunk_for_budget(&profile, Duration::from_millis(80)), Some(8));
        assert_eq!(
            prefill_chunk_with_live_work(
                &profile,
                Duration::from_millis(53),
                Duration::from_millis(5)
            ),
            Some(4)
        );
        assert_eq!(
            prefill_chunk_with_live_work(
                &profile,
                Duration::from_millis(79),
                Duration::from_millis(5)
            ),
            Some(1)
        );
    }

    #[test]
    fn system_tags_are_idempotent() {
        assert_eq!(Engine::wrap_system_prompt("be helpful"), "<system> be helpful <system>");
        assert_eq!(
            Engine::wrap_system_prompt("<system> be helpful <system>"),
            "<system> be helpful <system>"
        );
    }

    #[test]
    fn ticket_is_single_use_and_reserves_one_lane() {
        let now = Instant::now();
        let mut tickets = TicketRegistry::new(2);
        let ticket_hash = hash_ticket(&[7; TICKET_BYTES]);
        let lane = tickets.reserve(&[false, false], ticket_hash, claims(), now).unwrap();
        assert_eq!(lane, 0);
        assert_eq!(tickets.reserved_count(), 1);

        let (redeemed_lane, _) = tickets.redeem(ticket_hash, now).unwrap();
        assert_eq!(redeemed_lane, lane);
        assert_eq!(tickets.reserved_count(), 0);
        assert!(matches!(tickets.redeem(ticket_hash, now), Err(TicketRedeemError::Invalid)));
    }

    #[test]
    fn expired_ticket_releases_capacity() {
        let now = Instant::now();
        let mut tickets = TicketRegistry::new(1);
        let first = hash_ticket(&[1; TICKET_BYTES]);
        tickets.reserve(&[false], first, claims(), now).unwrap();
        assert_eq!(
            tickets.reserve(&[false], hash_ticket(&[2; TICKET_BYTES]), claims(), now),
            Err(TicketIssueError::Capacity)
        );
        assert_eq!(tickets.expire(now + TICKET_TTL), vec![0]);
        assert_eq!(tickets.reserved_count(), 0);
        assert!(matches!(tickets.redeem(first, now + TICKET_TTL), Err(TicketRedeemError::Invalid)));
        tickets
            .reserve(&[false], hash_ticket(&[2; TICKET_BYTES]), claims(), now + TICKET_TTL)
            .unwrap();
    }

    #[test]
    fn active_lanes_are_not_reserved() {
        let now = Instant::now();
        let mut tickets = TicketRegistry::new(2);
        let lane = tickets
            .reserve(&[true, false], hash_ticket(&[3; TICKET_BYTES]), claims(), now)
            .unwrap();
        assert_eq!(lane, 1);
        assert_eq!(
            tickets.reserve(&[true, false], hash_ticket(&[4; TICKET_BYTES]), claims(), now),
            Err(TicketIssueError::Capacity)
        );
    }

    #[test]
    fn generated_ticket_round_trips_and_malformed_ticket_is_rejected() {
        let (ticket, ticket_hash) = generate_ticket();
        assert_eq!(ticket.len(), 43);
        assert_eq!(decode_ticket(&ticket), Some(ticket_hash));
        assert_eq!(decode_ticket("not-a-ticket"), None);
        assert!(constant_time_eq(&secret_hash("correct"), &secret_hash("correct")));
        assert!(!constant_time_eq(&secret_hash("correct"), &secret_hash("incorrect")));
    }

    #[test]
    fn session_deadline_is_fixed_at_five_minutes() {
        assert_eq!(SESSION_DURATION, Duration::from_secs(300));
        let started = Instant::now();
        let deadline = started + SESSION_DURATION;
        assert!(!deadline_reached(deadline - Duration::from_nanos(1), deadline));
        assert!(deadline_reached(deadline, deadline));
        assert!(deadline_reached(deadline + TICK_PERIOD, deadline));
    }
}
