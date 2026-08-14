// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: MIT
//
// PersonaPlex prompt ordering and stream semantics are derived from the
// official NVIDIA PersonaPlex implementation. The surrounding Candle model
// and server integration are native Rust implementations.

use crate::lm::{Config as LmConfig, LmModel};
use crate::nn::MaybeQuantizedVarBuilder;
use crate::StreamMask;
use candle::{DType, Device, IndexOp, Result, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init, VarBuilder};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use std::path::Path;
use std::sync::Arc;

pub const FRAME_RATE: f64 = 12.5;
pub const SAMPLE_RATE: usize = 24_000;
pub const FRAME_SIZE: usize = 1_920;
pub const GENERATED_AUDIO_CODEBOOKS: usize = 8;
pub const INPUT_AUDIO_CODEBOOKS: usize = 8;
pub const AUDIO_CODEBOOKS: usize = 16;
pub const STREAMS: usize = AUDIO_CODEBOOKS + 1;
pub const DELAY_CACHE_LEN: usize = 4;
pub const AUDIO_CARD: u32 = 2_048;
pub const AUDIO_INITIAL_TOKEN: u32 = AUDIO_CARD;
pub const TEXT_CARD: u32 = 32_000;
pub const TEXT_INITIAL_TOKEN: u32 = TEXT_CARD;
pub const TEXT_PAD_TOKEN: u32 = 3;
pub const MAX_DELAY: usize = 1;
pub const PROMPT_SILENCE_FRAMES: usize = 6;

pub const DELAYS: [usize; STREAMS] = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1];
pub const SILENCE_TOKENS: [u32; GENERATED_AUDIO_CODEBOOKS] =
    [948, 243, 1178, 546, 1736, 1030, 1978, 2008];
pub const SINE_TOKENS: [u32; INPUT_AUDIO_CODEBOOKS] = [430, 1268, 381, 1611, 1095, 1495, 56, 472];

#[derive(Debug, Clone, PartialEq, Eq)]
enum TensorSource {
    Direct(String),
    SliceRows { source: String, slice: usize },
}

fn parse_indexed_prefix<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let (index, rest) = rest.split_once('.')?;
    Some((index.parse().ok()?, rest))
}

fn tensor_source(name: &str) -> TensorSource {
    let Some((slice, rest)) = parse_indexed_prefix(name, "depformer.") else {
        return TensorSource::Direct(name.to_string());
    };

    if rest == "linear_in.weight" {
        return TensorSource::Direct(format!("depformer_in.{slice}.weight"));
    }
    if rest == "linear_out.weight" {
        return TensorSource::Direct(format!("linears.{slice}.weight"));
    }
    if rest == "emb.weight" {
        return if slice == 0 {
            TensorSource::Direct("depformer_text_emb.weight".to_string())
        } else {
            TensorSource::Direct(format!("depformer_emb.{}.weight", slice - 1))
        };
    }

    let Some((layer, layer_rest)) = parse_indexed_prefix(rest, "transformer.layers.") else {
        return TensorSource::Direct(name.to_string());
    };
    if matches!(layer_rest, "norm1.alpha" | "norm2.alpha") {
        return TensorSource::Direct(format!("depformer.layers.{layer}.{layer_rest}"));
    }
    if matches!(layer_rest, "self_attn.in_proj_weight" | "self_attn.out_proj.weight") {
        return TensorSource::SliceRows {
            source: format!("depformer.layers.{layer}.{layer_rest}"),
            slice,
        };
    }
    if let Some(gating_rest) = layer_rest.strip_prefix("gating.") {
        return TensorSource::Direct(format!(
            "depformer.layers.{layer}.gating.{slice}.{gating_rest}"
        ));
    }
    TensorSource::Direct(name.to_string())
}

struct PersonaPlexBackend {
    tensors: candle::safetensors::MmapedSafetensors,
}

impl SimpleBackend for PersonaPlexBackend {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _hint: Init,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let tensor = match tensor_source(name) {
            TensorSource::Direct(source) => self.tensors.load(&source, device)?,
            TensorSource::SliceRows { source, slice } => {
                let rows = shape.dims().first().copied().ok_or_else(|| {
                    candle::Error::Msg(format!("cannot row-slice scalar tensor {name}"))
                })?;
                let packed = self.tensors.load(&source, device)?;
                let packed_rows = packed.dim(0)?;
                let expected_rows = rows * AUDIO_CODEBOOKS;
                if packed_rows != expected_rows {
                    candle::bail!(
                        "unexpected packed shape for {source}: first dimension {packed_rows}, expected {expected_rows}"
                    )
                }
                packed.narrow(0, slice * rows, rows)?.force_contiguous()?
            }
        }
        .to_dtype(dtype)?;
        if tensor.shape() != &shape {
            candle::bail!(
                "shape mismatch for {name}: expected {:?}, got {:?}",
                shape,
                tensor.shape()
            )
        }
        Ok(tensor)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        let source = match tensor_source(name) {
            TensorSource::Direct(source) | TensorSource::SliceRows { source, .. } => source,
        };
        self.tensors.get(&source).is_ok()
    }
}

/// Load the official NVIDIA PersonaPlex checkpoint without materializing a
/// second, Rust-specific copy of the 16.7 GB safetensors file.
pub fn load_model<P: AsRef<Path>>(
    model_file: P,
    dtype: DType,
    device: &Device,
    batch_size: Option<usize>,
) -> Result<LmModel> {
    let tensors = unsafe { candle::safetensors::MmapedSafetensors::new(model_file)? };
    let backend = PersonaPlexBackend { tensors };
    let vb = VarBuilder::from_backend(Box::new(backend), dtype, device.clone());
    let vb = MaybeQuantizedVarBuilder::Real(vb);
    let config = LmConfig::personaplex_7b();
    match batch_size {
        None => LmModel::new(&config, vb),
        Some(batch_size) => LmModel::batched(batch_size, &config, vb),
    }
}

#[derive(Clone)]
pub struct VoicePrompt {
    embeddings: Tensor,
    delay_cache: [[u32; DELAY_CACHE_LEN]; STREAMS],
}

impl VoicePrompt {
    /// Load an official PersonaPlex `.pt` voice prompt using Candle's
    /// non-executing PyTorch tensor reader.
    pub fn load<P: AsRef<Path>>(path: P, dtype: DType, device: &Device) -> Result<Self> {
        let tensors = candle::pickle::PthTensors::new(path, None)?;
        let embeddings = tensors
            .get("embeddings")?
            .ok_or_else(|| candle::Error::Msg("voice prompt has no embeddings tensor".into()))?
            .to_device(device)?
            .to_dtype(dtype)?;
        let (frames, one_a, one_b, dim) = embeddings.dims4()?;
        if frames == 0 || one_a != 1 || one_b != 1 || dim != 4096 {
            candle::bail!("unexpected voice embedding shape {:?}", embeddings.shape())
        }

        let cache = tensors
            .get("cache")?
            .ok_or_else(|| candle::Error::Msg("voice prompt has no cache tensor".into()))?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::I64)?;
        let cache = cache.to_vec3::<i64>()?;
        if cache.len() != 1 || cache[0].len() != STREAMS {
            candle::bail!("unexpected voice cache shape")
        }
        let mut delay_cache = [[0u32; DELAY_CACHE_LEN]; STREAMS];
        for (stream, values) in cache[0].iter().enumerate() {
            if values.len() != DELAY_CACHE_LEN {
                candle::bail!("unexpected voice cache length for stream {stream}")
            }
            for (position, &value) in values.iter().enumerate() {
                let max_token = if stream == 0 {
                    TEXT_INITIAL_TOKEN as i64
                } else {
                    AUDIO_INITIAL_TOKEN as i64
                };
                if !(0..=max_token).contains(&value) {
                    candle::bail!("invalid voice cache token {value}")
                }
                delay_cache[stream][position] = value as u32;
            }
        }
        Ok(Self { embeddings, delay_cache })
    }

    pub fn frames(&self) -> usize {
        self.embeddings.dim(0).unwrap_or(0)
    }

    pub fn embedding(&self, frame: usize) -> Result<Tensor> {
        if frame >= self.frames() {
            candle::bail!("voice prompt frame {frame} is out of range")
        }
        self.embeddings.i(frame)
    }

    pub fn delay_cache(&self) -> &[[u32; DELAY_CACHE_LEN]; STREAMS] {
        &self.delay_cache
    }
}

#[derive(Clone)]
pub struct StepInput {
    pub text: Option<u32>,
    pub agent_audio: Option<[u32; GENERATED_AUDIO_CODEBOOKS]>,
    pub user_audio: Option<[u32; INPUT_AUDIO_CODEBOOKS]>,
    pub embedding: Option<Tensor>,
}

impl StepInput {
    pub fn live(user_audio: [u32; INPUT_AUDIO_CODEBOOKS]) -> Self {
        Self { text: None, agent_audio: None, user_audio: Some(user_audio), embedding: None }
    }

    pub fn voice_embedding(embedding: Tensor) -> Self {
        Self {
            text: Some(TEXT_PAD_TOKEN),
            agent_audio: Some([AUDIO_INITIAL_TOKEN; GENERATED_AUDIO_CODEBOOKS]),
            user_audio: Some([AUDIO_INITIAL_TOKEN; INPUT_AUDIO_CODEBOOKS]),
            embedding: Some(embedding),
        }
    }

    pub fn prompt_silence() -> Self {
        Self {
            text: Some(TEXT_PAD_TOKEN),
            agent_audio: Some(SILENCE_TOKENS),
            user_audio: Some(SINE_TOKENS),
            embedding: None,
        }
    }

    pub fn text_prompt(token: u32) -> Self {
        Self {
            text: Some(token),
            agent_audio: Some(SILENCE_TOKENS),
            user_audio: Some(SINE_TOKENS),
            embedding: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub text_seed: u64,
    pub audio_seed: u64,
    pub text_temperature: f64,
    pub audio_temperature: f64,
    pub text_top_k: usize,
    pub audio_top_k: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            text_seed: 299_792_458,
            audio_seed: 299_792_458,
            text_temperature: 0.7,
            audio_temperature: 0.8,
            text_top_k: 25,
            audio_top_k: 250,
        }
    }
}

fn logits_processor(seed: u64, temperature: f64, top_k: usize) -> LogitsProcessor {
    LogitsProcessor::from_sampling(seed, Sampling::TopK { k: top_k, temperature })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LaneState {
    active: bool,
    offset: usize,
    cache: [[u32; DELAY_CACHE_LEN]; STREAMS],
    provided: [[bool; DELAY_CACHE_LEN]; STREAMS],
}

impl LaneState {
    fn new() -> Self {
        Self {
            active: false,
            offset: 0,
            cache: [[0; DELAY_CACHE_LEN]; STREAMS],
            provided: [[false; DELAY_CACHE_LEN]; STREAMS],
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
        self.active = true;
    }

    fn initial_token(stream: usize) -> u32 {
        if stream == 0 {
            TEXT_INITIAL_TOKEN
        } else {
            AUDIO_INITIAL_TOKEN
        }
    }

    fn provide(&mut self, stream: usize, token: u32) {
        let position = (self.offset + DELAYS[stream]) % DELAY_CACHE_LEN;
        self.cache[stream][position] = token;
        self.provided[stream][position] = true;
    }

    fn prepare(&mut self, input: &StepInput) -> Option<PreparedStep> {
        if let Some(text) = input.text {
            self.provide(0, text);
        }
        if let Some(agent) = input.agent_audio {
            for (codebook, token) in agent.into_iter().enumerate() {
                self.provide(1 + codebook, token);
            }
        }
        if let Some(user) = input.user_audio {
            for (codebook, token) in user.into_iter().enumerate() {
                self.provide(1 + GENERATED_AUDIO_CODEBOOKS + codebook, token);
            }
        }

        for (stream, delay) in DELAYS.into_iter().enumerate() {
            if self.offset <= delay {
                let position = self.offset % DELAY_CACHE_LEN;
                self.cache[stream][position] = Self::initial_token(stream);
                self.provided[stream][position] = true;
            }
        }

        if self.offset == 0 {
            for stream in 0..STREAMS {
                self.cache[stream][0] = Self::initial_token(stream);
            }
            self.offset = 1;
            // NVIDIA's step_embeddings initializes the delay cache and then
            // reuses the same stored embedding for the first model step. A
            // normal live/audio step instead consumes its first input only to
            // initialize streaming state.
            if input.embedding.is_some() {
                return self.prepare(input);
            }
            return None;
        }

        let model_position = (self.offset - 1) % DELAY_CACHE_LEN;
        let target_position = self.offset % DELAY_CACHE_LEN;
        let mut model_input = [0u32; STREAMS];
        let mut target = [0u32; STREAMS];
        let mut provided = [false; STREAMS];
        for stream in 0..STREAMS {
            model_input[stream] = self.cache[stream][model_position];
            target[stream] = self.cache[stream][target_position];
            provided[stream] = self.provided[stream][target_position];
        }
        Some(PreparedStep {
            model_input,
            target,
            provided,
            model_position,
            target_position,
            embedding: input.embedding.clone(),
        })
    }
}

#[derive(Clone)]
struct PreparedStep {
    model_input: [u32; STREAMS],
    target: [u32; STREAMS],
    provided: [bool; STREAMS],
    model_position: usize,
    target_position: usize,
    embedding: Option<Tensor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutput {
    pub text_token: u32,
    pub audio_tokens: [u32; AUDIO_CODEBOOKS],
}

pub struct BatchState {
    model: LmModel,
    lanes: Vec<LaneState>,
    text_logits_processors: Vec<LogitsProcessor>,
    audio_logits_processors: Vec<LogitsProcessor>,
}

impl BatchState {
    pub fn new(model: LmModel, batch_size: usize) -> Self {
        let default = SamplingConfig::default();
        let lanes = (0..batch_size).map(|_| LaneState::new()).collect();
        let text_logits_processors = (0..batch_size)
            .map(|lane| {
                logits_processor(
                    default.text_seed.wrapping_add(lane as u64),
                    default.text_temperature,
                    default.text_top_k,
                )
            })
            .collect();
        let audio_logits_processors = (0..batch_size)
            .map(|lane| {
                logits_processor(
                    default.audio_seed.wrapping_add(lane as u64),
                    default.audio_temperature,
                    default.audio_top_k,
                )
            })
            .collect();
        Self { model, lanes, text_logits_processors, audio_logits_processors }
    }

    pub fn batch_size(&self) -> usize {
        self.lanes.len()
    }

    pub fn device(&self) -> &Device {
        self.model.device()
    }

    pub fn activate_lane(&mut self, lane: usize, sampling: &SamplingConfig) -> Result<()> {
        if lane >= self.batch_size() {
            candle::bail!("batch lane {lane} is out of range")
        }
        self.model.reset_batch_idx(lane, self.batch_size())?;
        self.lanes[lane].reset();
        self.text_logits_processors[lane] =
            logits_processor(sampling.text_seed, sampling.text_temperature, sampling.text_top_k);
        self.audio_logits_processors[lane] =
            logits_processor(sampling.audio_seed, sampling.audio_temperature, sampling.audio_top_k);
        Ok(())
    }

    pub fn deactivate_lane(&mut self, lane: usize) -> Result<()> {
        if lane >= self.batch_size() {
            candle::bail!("batch lane {lane} is out of range")
        }
        self.model.reset_batch_idx(lane, self.batch_size())?;
        self.lanes[lane] = LaneState::new();
        Ok(())
    }

    pub fn set_voice_cache(
        &mut self,
        lane: usize,
        cache: &[[u32; DELAY_CACHE_LEN]; STREAMS],
    ) -> Result<()> {
        if lane >= self.batch_size() || !self.lanes[lane].active {
            candle::bail!("cannot set voice cache for inactive lane {lane}")
        }
        self.lanes[lane].cache = *cache;
        Ok(())
    }

    /// Run one generated position per live lane and, optionally, a longer
    /// fully teacher-forced prefix for one other lane in the same causal
    /// transformer forward.
    pub fn step_with_prefill(
        &mut self,
        inputs: &[Option<StepInput>],
        prefills: &[(usize, &[StepInput])],
    ) -> Result<(Vec<Option<StepOutput>>, Vec<usize>)> {
        let batch_size = self.batch_size();
        if inputs.len() != batch_size {
            candle::bail!("expected {batch_size} step inputs, got {}", inputs.len())
        }
        let mut has_prefill = vec![false; batch_size];
        for &(lane, _) in prefills {
            if lane >= batch_size || !self.lanes[lane].active {
                candle::bail!("cannot prefill inactive lane {lane}")
            }
            if inputs[lane].is_some() {
                candle::bail!("lane {lane} cannot generate and prefill in the same forward")
            }
            if std::mem::replace(&mut has_prefill[lane], true) {
                candle::bail!("lane {lane} has multiple prefill chunks")
            }
        }

        let mut prepared = vec![Vec::new(); batch_size];
        let mut generation_active = vec![false; batch_size];
        for (lane, input) in inputs.iter().enumerate() {
            let Some(input) = input else { continue };
            if !self.lanes[lane].active {
                candle::bail!("input provided for inactive lane {lane}")
            }
            if let Some(step) = self.lanes[lane].prepare(input) {
                prepared[lane].push(step);
                generation_active[lane] = true;
            }
        }

        let mut prefilled = vec![0; batch_size];
        for &(lane, prefill_inputs) in prefills {
            prepared[lane].reserve(prefill_inputs.len());
            for input in prefill_inputs {
                let Some(step) = self.lanes[lane].prepare(input) else { continue };
                if !step.provided.iter().all(|provided| *provided) {
                    candle::bail!("PersonaPlex prefill input has an unforced target")
                }
                for stream in 0..STREAMS {
                    self.lanes[lane].provided[stream][step.model_position] = false;
                }
                self.lanes[lane].offset += 1;
                prepared[lane].push(step);
                prefilled[lane] += 1;
            }
        }

        let mut outputs = vec![None; batch_size];
        let active_steps = prepared.iter().map(Vec::len).collect::<Vec<_>>();
        let steps = active_steps.iter().copied().max().unwrap_or(0);
        if steps == 0 {
            return Ok((outputs, prefilled));
        }

        let mut text_ids = vec![TEXT_INITIAL_TOKEN; batch_size * steps];
        let mut audio_ids = vec![vec![AUDIO_INITIAL_TOKEN; batch_size * steps]; AUDIO_CODEBOOKS];
        for (lane, lane_steps) in prepared.iter().enumerate() {
            for (position, step) in lane_steps.iter().enumerate() {
                text_ids[lane * steps + position] = step.model_input[0];
                for (codebook, ids) in audio_ids.iter_mut().enumerate() {
                    ids[lane * steps + position] = step.model_input[1 + codebook];
                }
            }
        }
        let device = self.model.device().clone();
        let text_ids = Tensor::from_vec(text_ids, (batch_size, steps), &device)?;
        let audio_ids = audio_ids
            .into_iter()
            .map(|tokens| Tensor::from_vec(tokens, (batch_size, steps), &device))
            .collect::<Result<Vec<_>>>()?;
        let token_embeddings = self.model.embed_tokens(&text_ids, &audio_ids)?;
        let hidden_size = token_embeddings.dim(2)?;
        let mut batch_rows = Vec::with_capacity(batch_size);
        for (lane, lane_steps) in prepared.iter().enumerate() {
            let mut positions = Vec::with_capacity(steps);
            for position in 0..steps {
                let embedding = match lane_steps
                    .get(position)
                    .and_then(|step| step.embedding.as_ref())
                {
                    Some(embedding) => {
                        if embedding.dims3()? != (1, 1, hidden_size) {
                            candle::bail!(
                                "unexpected prompt embedding shape in lane {lane} at position {position}: {:?}",
                                embedding.shape()
                            )
                        }
                        embedding.clone()
                    }
                    None => token_embeddings.i((lane..lane + 1, position..position + 1))?,
                };
                positions.push(embedding);
            }
            batch_rows.push(Tensor::cat(&positions, 1)?);
        }
        let embeddings = Tensor::cat(&batch_rows, 0)?;
        let mask = StreamMask::new_active_steps(active_steps, &device)?;
        let transformer_output = self.model.prefill_embeddings(&embeddings, None, &mask)?;

        if !generation_active.iter().any(|active| *active) {
            return Ok((outputs, prefilled));
        }
        let first_positions = transformer_output.narrow(1, 0, 1)?.contiguous()?;
        let (text_logits, hidden) = self.model.project_transformer_output(&first_positions)?;

        let mut selected_text = vec![TEXT_PAD_TOKEN; batch_size];
        let mut forced_audio = vec![vec![None; AUDIO_CODEBOOKS]; batch_size];
        for lane in 0..batch_size {
            if !generation_active[lane] {
                continue;
            }
            let step = &prepared[lane][0];
            let sampled = self.text_logits_processors[lane].sample(&text_logits.i((lane, 0))?)?;
            selected_text[lane] = if step.provided[0] { step.target[0] } else { sampled };
            for (codebook, forced) in forced_audio[lane].iter_mut().enumerate() {
                if step.provided[1 + codebook] {
                    *forced = Some(step.target[1 + codebook]);
                }
            }
        }
        let sampled_audio = self
            .model
            .depformer_sample_batched(
                &hidden,
                &selected_text,
                &forced_audio,
                &mut self.audio_logits_processors,
                &generation_active,
            )?
            .ok_or_else(|| candle::Error::Msg("PersonaPlex model has no DepFormer".into()))?;

        for lane in 0..batch_size {
            if !generation_active[lane] {
                continue;
            }
            let step = &prepared[lane][0];
            let lane_state = &mut self.lanes[lane];
            for stream in 0..STREAMS {
                lane_state.provided[stream][step.model_position] = false;
            }
            if !step.provided[0] {
                lane_state.cache[0][step.target_position] = selected_text[lane];
            }
            for (codebook, &sampled) in sampled_audio[lane].iter().enumerate() {
                if !step.provided[1 + codebook] {
                    lane_state.cache[1 + codebook][step.target_position] = sampled;
                }
            }

            if lane_state.offset > MAX_DELAY {
                let mut audio_tokens = [0u32; AUDIO_CODEBOOKS];
                let text_position = (lane_state.offset - MAX_DELAY + DELAYS[0]) % DELAY_CACHE_LEN;
                let text_token = lane_state.cache[0][text_position];
                for (codebook, audio_token) in audio_tokens.iter_mut().enumerate() {
                    let stream = 1 + codebook;
                    let position =
                        (lane_state.offset - MAX_DELAY + DELAYS[stream]) % DELAY_CACHE_LEN;
                    *audio_token = lane_state.cache[stream][position];
                }
                outputs[lane] = Some(StepOutput { text_token, audio_tokens });
            }
            lane_state.offset += 1;
        }
        Ok((outputs, prefilled))
    }

    /// Advance one lane through a fully teacher-forced prompt chunk without
    /// computing unused output logits or running the DepFormer.
    pub fn prefill_lane(&mut self, lane: usize, inputs: &[StepInput]) -> Result<usize> {
        let live_inputs = vec![None; self.batch_size()];
        let (_, prefilled) = self.step_with_prefill(&live_inputs, &[(lane, inputs)])?;
        Ok(prefilled[lane])
    }

    pub fn step(&mut self, inputs: &[Option<StepInput>]) -> Result<Vec<Option<StepOutput>>> {
        let (outputs, _) = self.step_with_prefill(inputs, &[])?;
        Ok(outputs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptPhase {
    Voice,
    SilenceAfterVoice,
    Text,
    SilenceAfterText,
    Complete,
}

pub struct PromptFrame {
    pub input: StepInput,
    pub apply_voice_cache_after: bool,
}

pub struct PromptChunk {
    pub inputs: Vec<StepInput>,
    pub apply_voice_cache_after: bool,
}

pub struct PromptCursor {
    voice: Arc<VoicePrompt>,
    text_tokens: Vec<u32>,
    phase: PromptPhase,
    position: usize,
}

impl PromptCursor {
    pub fn new(voice: Arc<VoicePrompt>, text_tokens: Vec<u32>) -> Self {
        Self { voice, text_tokens, phase: PromptPhase::Voice, position: 0 }
    }

    pub fn phase(&self) -> PromptPhase {
        self.phase
    }

    pub fn voice_cache(&self) -> &[[u32; DELAY_CACHE_LEN]; STREAMS] {
        self.voice.delay_cache()
    }

    pub fn next_frame(&mut self) -> Result<Option<PromptFrame>> {
        loop {
            match self.phase {
                PromptPhase::Voice => {
                    if self.position < self.voice.frames() {
                        let position = self.position;
                        self.position += 1;
                        let apply_voice_cache_after = self.position == self.voice.frames();
                        return Ok(Some(PromptFrame {
                            input: StepInput::voice_embedding(self.voice.embedding(position)?),
                            apply_voice_cache_after,
                        }));
                    }
                    self.phase = PromptPhase::SilenceAfterVoice;
                    self.position = 0;
                }
                PromptPhase::SilenceAfterVoice => {
                    if self.position < PROMPT_SILENCE_FRAMES {
                        self.position += 1;
                        return Ok(Some(PromptFrame {
                            input: StepInput::prompt_silence(),
                            apply_voice_cache_after: false,
                        }));
                    }
                    self.phase = PromptPhase::Text;
                    self.position = 0;
                }
                PromptPhase::Text => {
                    if let Some(&token) = self.text_tokens.get(self.position) {
                        self.position += 1;
                        return Ok(Some(PromptFrame {
                            input: StepInput::text_prompt(token),
                            apply_voice_cache_after: false,
                        }));
                    }
                    self.phase = PromptPhase::SilenceAfterText;
                    self.position = 0;
                }
                PromptPhase::SilenceAfterText => {
                    if self.position < PROMPT_SILENCE_FRAMES {
                        self.position += 1;
                        return Ok(Some(PromptFrame {
                            input: StepInput::prompt_silence(),
                            apply_voice_cache_after: false,
                        }));
                    }
                    self.phase = PromptPhase::Complete;
                    self.position = 0;
                }
                PromptPhase::Complete => return Ok(None),
            }
        }
    }

    /// Return at most `max_frames` prompt positions, stopping at the voice
    /// cache boundary so the caller can install that cache before preparing
    /// any following silence or text positions.
    pub fn next_chunk(&mut self, max_frames: usize) -> Result<PromptChunk> {
        if max_frames == 0 {
            candle::bail!("prompt chunk size must be greater than zero")
        }
        let mut inputs = Vec::with_capacity(max_frames);
        let mut apply_voice_cache_after = false;
        while inputs.len() < max_frames {
            let Some(frame) = self.next_frame()? else { break };
            inputs.push(frame.input);
            if frame.apply_voice_cache_after {
                apply_voice_cache_after = true;
                break;
            }
        }
        Ok(PromptChunk { inputs, apply_voice_cache_after })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model(batch_size: usize, varmap: &candle_nn::VarMap) -> Result<LmModel> {
        let mut config = LmConfig::personaplex_7b();
        config.transformer.d_model = 8;
        config.transformer.num_heads = 2;
        config.transformer.num_layers = 2;
        config.transformer.dim_feedforward = 32;
        config.transformer.context = 16;
        config.transformer.max_seq_len = 64;
        let depformer = config.depformer.as_mut().unwrap();
        depformer.transformer.d_model = 8;
        depformer.transformer.num_heads = 2;
        depformer.transformer.num_layers = 2;
        depformer.transformer.dim_feedforward = 32;
        depformer.transformer.context = AUDIO_CODEBOOKS;
        depformer.transformer.max_seq_len = 64;
        let vb = VarBuilder::from_varmap(varmap, DType::F32, &Device::Cpu);
        LmModel::batched(batch_size, &config, MaybeQuantizedVarBuilder::Real(vb))
    }

    #[test]
    fn maps_personaplex_checkpoint_names() {
        assert_eq!(
            tensor_source("text_emb.weight"),
            TensorSource::Direct("text_emb.weight".into())
        );
        assert_eq!(
            tensor_source("depformer.0.emb.weight"),
            TensorSource::Direct("depformer_text_emb.weight".into())
        );
        assert_eq!(
            tensor_source("depformer.15.emb.weight"),
            TensorSource::Direct("depformer_emb.14.weight".into())
        );
        assert_eq!(
            tensor_source("depformer.8.transformer.layers.5.gating.linear_in.weight"),
            TensorSource::Direct("depformer.layers.5.gating.8.linear_in.weight".into())
        );
        assert_eq!(
            tensor_source("depformer.12.transformer.layers.3.self_attn.in_proj_weight"),
            TensorSource::SliceRows {
                source: "depformer.layers.3.self_attn.in_proj_weight".into(),
                slice: 12,
            }
        );
    }

    #[test]
    fn lane_delay_ring_matches_personaplex_layout() {
        let mut lane = LaneState::new();
        lane.reset();
        let first = StepInput::live([10, 11, 12, 13, 14, 15, 16, 17]);
        assert!(lane.prepare(&first).is_none());
        assert_eq!(lane.offset, 1);
        assert_eq!(lane.cache[0][0], TEXT_INITIAL_TOKEN);
        assert_eq!(lane.cache[1][0], AUDIO_INITIAL_TOKEN);

        let second = StepInput::live([20, 21, 22, 23, 24, 25, 26, 27]);
        let prepared = lane.prepare(&second).unwrap();
        assert_eq!(
            prepared.model_input,
            [
                TEXT_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
                AUDIO_INITIAL_TOKEN,
            ]
        );
        assert_eq!(prepared.target[9], 20);
        assert!(prepared.provided[9]);
        assert_eq!(lane.cache[10][2], 21);
        assert!(lane.provided[10][2]);
    }

    #[test]
    fn first_voice_embedding_is_replayed_after_delay_initialization() -> Result<()> {
        let mut lane = LaneState::new();
        lane.reset();
        let embedding = Tensor::zeros((1, 1, 4096), DType::F32, &Device::Cpu)?;
        let prepared = lane
            .prepare(&StepInput::voice_embedding(embedding))
            .expect("voice replay must produce the first model step");

        assert_eq!(lane.offset, 1);
        assert_eq!(prepared.model_position, 0);
        assert_eq!(prepared.target_position, 1);
        assert!(prepared.embedding.is_some());
        assert!(prepared.provided.into_iter().all(|provided| provided));
        Ok(())
    }

    #[test]
    fn prompt_chunks_stop_at_voice_cache_boundary() -> Result<()> {
        let voice = Arc::new(VoicePrompt {
            embeddings: Tensor::zeros((3, 1, 1, 4096), DType::F32, &Device::Cpu)?,
            delay_cache: [[0; DELAY_CACHE_LEN]; STREAMS],
        });
        let mut cursor = PromptCursor::new(voice, vec![10, 11]);

        let first = cursor.next_chunk(2)?;
        assert_eq!(first.inputs.len(), 2);
        assert!(!first.apply_voice_cache_after);

        let boundary = cursor.next_chunk(8)?;
        assert_eq!(boundary.inputs.len(), 1);
        assert!(boundary.apply_voice_cache_after);

        let after = cursor.next_chunk(8)?;
        assert_eq!(after.inputs.len(), PROMPT_SILENCE_FRAMES + 2);
        assert!(!after.apply_voice_cache_after);
        Ok(())
    }

    #[test]
    fn sequence_prefill_matches_single_position_prefill() -> Result<()> {
        let varmap = candle_nn::VarMap::new();
        let mut scalar = BatchState::new(tiny_model(1, &varmap)?, 1);
        let mut chunked = BatchState::new(tiny_model(1, &varmap)?, 1);
        let sampling = SamplingConfig { text_seed: 17, audio_seed: 23, ..Default::default() };
        scalar.activate_lane(0, &sampling)?;
        chunked.activate_lane(0, &sampling)?;

        let prompt = (100..106).map(StepInput::text_prompt).collect::<Vec<_>>();
        let mut scalar_positions = 0;
        for input in &prompt {
            scalar_positions += scalar.prefill_lane(0, std::slice::from_ref(input))?;
        }
        let chunked_positions = chunked.prefill_lane(0, &prompt)?;
        assert_eq!(chunked_positions, scalar_positions);
        assert_eq!(chunked.lanes, scalar.lanes);

        for step in 0..6u32 {
            let user = [200 + step; INPUT_AUDIO_CODEBOOKS];
            assert_eq!(
                chunked.step(&[Some(StepInput::live(user))])?,
                scalar.step(&[Some(StepInput::live(user))])?
            );
        }
        Ok(())
    }

    #[test]
    fn sequence_prefill_does_not_advance_an_inactive_lane() -> Result<()> {
        let varmap = candle_nn::VarMap::new();
        let mut baseline = BatchState::new(tiny_model(2, &varmap)?, 2);
        let mut prefilling = BatchState::new(tiny_model(2, &varmap)?, 2);
        let sampling = SamplingConfig { text_seed: 29, audio_seed: 31, ..Default::default() };
        for lane in 0..2 {
            baseline.activate_lane(lane, &sampling)?;
            prefilling.activate_lane(lane, &sampling)?;
        }

        let prompt = (300..306).map(StepInput::text_prompt).collect::<Vec<_>>();
        prefilling.prefill_lane(0, &prompt)?;
        assert_eq!(prefilling.lanes[1], baseline.lanes[1]);

        for step in 0..6u32 {
            let user = [400 + step; INPUT_AUDIO_CODEBOOKS];
            let expected = baseline.step(&[None, Some(StepInput::live(user))])?;
            let actual = prefilling.step(&[None, Some(StepInput::live(user))])?;
            assert_eq!(actual[1], expected[1]);
        }
        Ok(())
    }

    #[test]
    fn live_generation_matches_when_another_lane_bulk_prefills() -> Result<()> {
        let varmap = candle_nn::VarMap::new();
        let mut baseline = BatchState::new(tiny_model(2, &varmap)?, 2);
        let mut mixed = BatchState::new(tiny_model(2, &varmap)?, 2);
        let sampling = SamplingConfig { text_seed: 37, audio_seed: 41, ..Default::default() };
        for lane in 0..2 {
            baseline.activate_lane(lane, &sampling)?;
            mixed.activate_lane(lane, &sampling)?;
        }

        for step in 0..6u32 {
            let user = [500 + step; INPUT_AUDIO_CODEBOOKS];
            let prompt = (0..4)
                .map(|position| StepInput::text_prompt(600 + step * 4 + position))
                .collect::<Vec<_>>();
            let expected = baseline.step(&[None, Some(StepInput::live(user))])?;
            let (actual, advanced) =
                mixed.step_with_prefill(&[None, Some(StepInput::live(user))], &[(0, &prompt)])?;
            assert!(advanced[0] > 0);
            assert_eq!(actual[1], expected[1]);
        }
        Ok(())
    }

    #[test]
    fn simultaneous_prompt_lanes_match_independent_prefills() -> Result<()> {
        let varmap = candle_nn::VarMap::new();
        let mut independent = BatchState::new(tiny_model(3, &varmap)?, 3);
        let mut batched = BatchState::new(tiny_model(3, &varmap)?, 3);
        let sampling = SamplingConfig { text_seed: 43, audio_seed: 47, ..Default::default() };
        for lane in 0..3 {
            independent.activate_lane(lane, &sampling)?;
            batched.activate_lane(lane, &sampling)?;
        }

        let first = (700..706).map(StepInput::text_prompt).collect::<Vec<_>>();
        let second = (800..804).map(StepInput::text_prompt).collect::<Vec<_>>();
        independent.prefill_lane(0, &first)?;
        independent.prefill_lane(1, &second)?;
        let expected =
            independent.step(&[None, None, Some(StepInput::live([900; INPUT_AUDIO_CODEBOOKS]))])?;
        let (actual, advanced) = batched.step_with_prefill(
            &[None, None, Some(StepInput::live([900; INPUT_AUDIO_CODEBOOKS]))],
            &[(0, &first), (1, &second)],
        )?;
        assert_eq!(advanced, vec![5, 3, 0]);
        assert_eq!(batched.lanes, independent.lanes);
        assert_eq!(actual[2], expected[2]);

        for step in 0..4u32 {
            let user = [1_000 + step; INPUT_AUDIO_CODEBOOKS];
            assert_eq!(
                batched.step(&[
                    Some(StepInput::live(user)),
                    Some(StepInput::live(user)),
                    Some(StepInput::live(user)),
                ])?,
                independent.step(&[
                    Some(StepInput::live(user)),
                    Some(StepInput::live(user)),
                    Some(StepInput::live(user)),
                ])?
            );
        }
        Ok(())
    }

    #[test]
    fn loads_official_voice_prompt_when_configured() -> Result<()> {
        let Ok(path) = std::env::var("PERSONAPLEX_TEST_VOICE") else {
            return Ok(());
        };
        let prompt = VoicePrompt::load(path, DType::F32, &Device::Cpu)?;
        assert!(prompt.frames() > 0);
        assert_eq!(prompt.embedding(0)?.dims3()?, (1, 1, 4096));
        assert_eq!(prompt.delay_cache()[0], [TEXT_PAD_TOKEN; DELAY_CACHE_LEN]);
        Ok(())
    }

    #[test]
    fn batched_generation_matches_batch_one_and_isolates_inactive_lane() -> Result<()> {
        let varmap = candle_nn::VarMap::new();
        let mut single = BatchState::new(tiny_model(1, &varmap)?, 1);
        let mut batch = BatchState::new(tiny_model(2, &varmap)?, 2);
        let sampling = SamplingConfig { text_seed: 7, audio_seed: 11, ..SamplingConfig::default() };
        single.activate_lane(0, &sampling)?;
        batch.activate_lane(0, &sampling)?;
        batch.activate_lane(1, &sampling)?;

        for step in 0..6u32 {
            let user = [step, step + 1, step + 2, step + 3, step + 4, step + 5, step + 6, step + 7];
            let expected = single.step(&[Some(StepInput::live(user))])?;
            let actual = batch.step(&[Some(StepInput::live(user)), Some(StepInput::live(user))])?;
            assert_eq!(actual[0], expected[0]);
            assert_eq!(actual[1], expected[0]);
        }

        batch.deactivate_lane(0)?;
        for step in 6..9u32 {
            let user = [step; INPUT_AUDIO_CODEBOOKS];
            let expected = single.step(&[Some(StepInput::live(user))])?;
            let actual = batch.step(&[None, Some(StepInput::live(user))])?;
            assert_eq!(actual[1], expected[0]);
        }

        let mut fresh = BatchState::new(tiny_model(1, &varmap)?, 1);
        fresh.activate_lane(0, &sampling)?;
        batch.activate_lane(0, &sampling)?;
        for step in 0..6u32 {
            let user = [100 + step; INPUT_AUDIO_CODEBOOKS];
            let expected = fresh.step(&[Some(StepInput::live(user))])?;
            let actual = batch.step(&[Some(StepInput::live(user)), None])?;
            assert_eq!(actual[0], expected[0]);
        }
        Ok(())
    }
}
