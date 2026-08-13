// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

use crate::{standalone, stream_both, StandaloneArgs};
use anyhow::{Context, Result};
use axum::extract::ws;
use candle::{Device, Tensor};
use futures_util::StreamExt;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const TICK_PERIOD: Duration = Duration::from_millis(80);
const WARMUP_DISCARD_STEPS: usize = 2;
const WARMUP_MEASURE_STEPS: usize = 4;

fn default_hf_repo() -> String {
    "nvidia/personaplex-7b-v1".to_string()
}

fn default_batch_size() -> usize {
    1
}

fn default_buffer_frames() -> usize {
    3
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
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_buffer_frames")]
    pub max_buffer_frames: usize,
    #[serde(default = "default_voice")]
    pub default_voice: String,
    #[serde(default = "default_text_prompt")]
    pub default_text_prompt: String,
    #[serde(default = "default_true")]
    pub enforce_realtime: bool,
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
    Error(String),
}

type OutputSender = tokio::sync::mpsc::UnboundedSender<EngineOutput>;

enum Command {
    Join {
        voice: String,
        text_prompt: String,
        sampling: moshi::personaplex::SamplingConfig,
        output: OutputSender,
        response: tokio::sync::oneshot::Sender<std::result::Result<SessionKey, String>>,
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
    generations: Vec<u64>,
    commands: std::sync::mpsc::Receiver<Command>,
    device: Device,
    max_buffer_samples: usize,
    enforce_realtime: bool,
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
            generations: vec![0; config.batch_size],
            commands,
            device,
            max_buffer_samples: config.max_buffer_frames * moshi::personaplex::FRAME_SIZE,
            enforce_realtime: config.enforce_realtime,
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
        Ok(engine)
    }

    /// Exercise the exact live path at configured batch size before the
    /// service accepts clients. This catches OOMs, checkpoint mismatches, and
    /// GPUs that cannot sustain the global 80 ms deadline.
    fn warmup_full_batch(&mut self) -> Result<Vec<Duration>> {
        let batch_size = self.slots.len();
        let sampling = moshi::personaplex::SamplingConfig::default();
        for lane in 0..batch_size {
            self.batch.activate_lane(lane, &sampling)?;
        }

        let result = (|| {
            self.device.synchronize()?;
            let mut timings = Vec::with_capacity(WARMUP_MEASURE_STEPS);
            for step in 0..WARMUP_DISCARD_STEPS + WARMUP_MEASURE_STEPS {
                let started = Instant::now();
                let pcm = Tensor::zeros(
                    (batch_size, 1, moshi::personaplex::FRAME_SIZE),
                    candle::DType::F32,
                    &self.device,
                )?;
                let all_active = vec![true; batch_size];
                let mask = moshi::StreamMask::new(all_active, &self.device)?;
                let encoded = self.mimi.encode_step(&pcm.into(), &mask)?;
                let mut inputs = vec![
                    Some(moshi::personaplex::StepInput::live(
                        moshi::personaplex::SILENCE_TOKENS,
                    ));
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
                self.device.synchronize()?;
                if step >= WARMUP_DISCARD_STEPS {
                    timings.push(started.elapsed());
                }
            }
            Ok(timings)
        })();

        for lane in 0..batch_size {
            self.batch.deactivate_lane(lane)?;
        }
        self.mimi.reset_state();
        result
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

    fn join(
        &mut self,
        voice_name: String,
        text_prompt: String,
        sampling: moshi::personaplex::SamplingConfig,
        output: OutputSender,
    ) -> std::result::Result<SessionKey, String> {
        let lane = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| "no free PersonaPlex batch lanes".to_string())?;
        let voice = self
            .voices
            .get(&voice_name)
            .cloned()
            .ok_or_else(|| format!("unknown voice '{voice_name}'"))?;
        let text_tokens = self.encode_prompt(&text_prompt).map_err(|error| error.to_string())?;
        self.batch.activate_lane(lane, &sampling).map_err(|error| error.to_string())?;
        self.mimi.reset_batch_idx(lane, self.slots.len()).map_err(|error| error.to_string())?;
        self.generations[lane] = self.generations[lane].wrapping_add(1).max(1);
        let key = SessionKey { lane, generation: self.generations[lane] };
        self.slots[lane] = Some(Slot {
            key,
            output,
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
            Command::Join { voice, text_prompt, sampling, output, response } => {
                let result = self.join(voice, text_prompt, sampling, output);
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

    fn run_tick(&mut self, tick_id: u64) -> Result<()> {
        self.drain_commands();
        if self.slots.iter().all(Option::is_none) {
            return Ok(());
        }

        let batch_size = self.slots.len();
        let mut inputs = vec![None; batch_size];
        let mut live_mask = vec![false; batch_size];
        let mut batch_pcm = vec![0f32; batch_size * moshi::personaplex::FRAME_SIZE];
        let mut voice_cache_after = vec![None; batch_size];

        for lane in 0..batch_size {
            let Some(slot) = self.slots[lane].as_mut() else { continue };
            match &mut slot.mode {
                SlotMode::Prompting(cursor) => match cursor.next_frame()? {
                    Some(frame) => {
                        if frame.apply_voice_cache_after {
                            voice_cache_after[lane] = Some(*cursor.voice_cache());
                        }
                        inputs[lane] = Some(frame.input);
                    }
                    None => {
                        slot.mode = SlotMode::Live;
                        let _ = slot.output.send(EngineOutput::Ready);
                    }
                },
                SlotMode::Live => {
                    live_mask[lane] = true;
                }
            }
        }

        for (lane, is_live) in live_mask.iter().copied().enumerate() {
            if is_live {
                self.live_pcm(lane, &mut batch_pcm);
            }
        }

        if live_mask.iter().any(|active| *active) {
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

        let outputs = self.batch.step(&inputs)?;
        for (lane, cache) in voice_cache_after.into_iter().enumerate() {
            if let Some(cache) = cache {
                self.batch.set_voice_cache(lane, &cache)?;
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
            if let Err(error) = self.run_tick(tick.id) {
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
                if self.enforce_realtime && elapsed >= TICK_PERIOD {
                    self.fail_all(format!(
                        "server exceeded the 80ms model deadline ({:.2}ms)",
                        elapsed.as_secs_f64() * 1000.
                    ));
                }
            }
        }
    }
}

#[derive(Clone)]
struct Service {
    commands: std::sync::mpsc::Sender<Command>,
    default_voice: String,
    default_text_prompt: String,
}

impl Service {
    fn new(args: &StandaloneArgs, config: &Config) -> Result<Self> {
        let (commands, receiver) = std::sync::mpsc::channel();
        let engine = Engine::new(args, config, receiver)?;
        let thread = std::thread::Builder::new().name("personaplex-80ms-clock".into());
        thread.spawn(move || engine.run())?;
        Ok(Self {
            commands,
            default_voice: config.default_voice.clone(),
            default_text_prompt: config.default_text_prompt.clone(),
        })
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
struct SessionQuery {
    voice_prompt: Option<String>,
    text_prompt: Option<String>,
    text_temperature: Option<f64>,
    text_topk: Option<usize>,
    audio_temperature: Option<f64>,
    audio_topk: Option<usize>,
    text_seed: Option<u64>,
    audio_seed: Option<u64>,
    seed: Option<u64>,
}

impl SessionQuery {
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
            EngineOutput::Error(message) => {
                tracing::error!(%message, "PersonaPlex session error");
                break;
            }
        }
    }
    Ok(())
}

async fn handle_socket(
    socket: ws::WebSocket,
    service: Arc<Service>,
    query: SessionQuery,
) -> Result<()> {
    let (output_tx, output_rx) = tokio::sync::mpsc::unbounded_channel();
    let (response_tx, response_rx) = tokio::sync::oneshot::channel();
    let voice = query.voice_prompt.clone().unwrap_or_else(|| service.default_voice.clone());
    let text_prompt = query
        .text_prompt
        .clone()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| service.default_text_prompt.clone());
    service.commands.send(Command::Join {
        voice,
        text_prompt,
        sampling: query.sampling(),
        output: output_tx,
        response: response_tx,
    })?;
    let key = response_rx.await?.map_err(anyhow::Error::msg)?;

    let (sender, receiver) = socket.split();
    let sender = stream_both::MsgSender::new(sender)?;
    let (pcm_tx, pcm_rx) = std::sync::mpsc::channel();
    let (recv_socket, recv_decode) = stream_both::spawn_recv_loops(receiver, pcm_tx)?;
    let command_tx = service.commands.clone();
    let forward_pcm = tokio::task::spawn_blocking(move || {
        while let Ok(pcm) = pcm_rx.recv() {
            if command_tx.send(Command::Audio { key, pcm }).is_err() {
                break;
            }
        }
    });
    let send_output = tokio::spawn(output_loop(output_rx, sender));

    tokio::select! {
        result = recv_socket => tracing::debug!(?result, "PersonaPlex websocket receiver ended"),
        result = recv_decode => tracing::debug!(?result, "PersonaPlex Opus decoder ended"),
        result = forward_pcm => tracing::debug!(?result, "PersonaPlex PCM forwarder ended"),
        result = send_output => tracing::debug!(?result, "PersonaPlex sender ended"),
    }
    let _ = service.commands.send(Command::Disconnect { key });
    Ok(())
}

async fn stream_handler(
    ws: ws::WebSocketUpgrade,
    axum::extract::State(service): axum::extract::State<Arc<Service>>,
    axum::extract::Query(query): axum::extract::Query<SessionQuery>,
) -> impl axum::response::IntoResponse {
    ws.on_upgrade(move |socket| async move {
        if let Err(error) = handle_socket(socket, service, query).await {
            tracing::error!(?error, "PersonaPlex websocket failed");
        }
    })
}

pub async fn run(args: &StandaloneArgs, config: &Config) -> Result<()> {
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
    let address = format!("{}:{}", config.addr, config.port).parse()?;
    let service = Arc::new(Service::new(args, config)?);
    let app = axum::Router::new()
        .route("/api/chat", axum::routing::get(stream_handler))
        .fallback_service(
            tower_http::services::ServeDir::new(&config.static_dir)
                .append_index_html_on_directories(true),
        )
        .layer(tower::ServiceBuilder::new().layer(tower_http::trace::TraceLayer::new_for_http()))
        .with_state(service);
    tracing::info!(%address, batch_size = config.batch_size, "PersonaPlex listening");
    axum_server::bind_rustls(address, tls)
        .serve(app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn system_tags_are_idempotent() {
        assert_eq!(Engine::wrap_system_prompt("be helpful"), "<system> be helpful <system>");
        assert_eq!(
            Engine::wrap_system_prompt("<system> be helpful <system>"),
            "<system> be helpful <system>"
        );
    }
}
