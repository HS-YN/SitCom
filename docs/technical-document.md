# SitCom Technical Document

SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance (NeurIPS 2026).

## Overview

People in group conversations often lose track of who said what, miss a turn, or forget something said minutes earlier.
SitCom introduces *Situated Communication Assistance*: an assistant that listens alongside the wearer through binaural audio, records **who** said **what**, **when** and **where** as a Rich Situated Transcription (RST), and answers questions on demand, including questions asked while the conversation is still going.
The project consists of a large egocentric multi-party dialogue corpus (15.8k synthetic listener-hours plus 144 h of re-curated real recordings), a human-validated benchmark (SitCom-Bench, 4,173 questions), and a perceive-then-respond baseline (Sitformer).

## Features

| Area | Supported in this repository |
| --- | --- |
| Inference | Binaural audio → RST (`sitformer-infer`); RST + question → answer (`sitformer-answer`); Python API (`Sitformer`, `Perceiver`, `RST`, `Responder`) |
| Model | Sitformer Perceiver: binaural Sortformer with four speaker slots, wearer identification (SELF) and eight direction-of-arrival (DOA) bins; multi-talker Parakeet transcription; Qwen3.5-4B Responder |
| Outputs | `rst.json` / `rst.xml` (timestamped turns, wearer labeled `ego`), speaker activity, SELF and DOA arrays, `answer.json` |
| Evaluation | SitCom-Bench scorer reproducing the paper's benchmark metrics (`bench.score`); adapter harness to run any model on the benchmark (`bench.evaluate`) |
| Dataset | SitCom-MPSD, SitCom-Syn and SitCom-Bench on Hugging Face (see [Datasets](#datasets)) |
| Simulation | SoundSpaces 2.0 adapter with Head and Torso Simulator (HATS) geometry: material table builder, render check, and binaural impulse-response (IR) extraction with optional head-turn trajectories |

### Datasets

| Dataset | Contents |
| --- | --- |
| [SitCom-MPSD](https://huggingface.co/datasets/yhytoto12/SitCom-MPSD) | Scripts from 3,000 conversations, with clean synthesized speech and backchannels |
| [SitCom-Syn](https://huggingface.co/datasets/yhytoto12/SitCom-Syn) | 27,000 spatial render configurations with binaural audio by stage and listener; joins to MPSD on `script_id` |
| [SitCom-Bench](https://huggingface.co/datasets/yhytoto12/SitCom-Bench) | 2,085 general and 2,088 in-the-moment questions, options and references; audio for SitCom, AMI and EasyCom clips (EgoCom: annotations only) |

## Environment / Requirements

| Item | Requirement |
| --- | --- |
| GPU | NVIDIA GPU (4× Quadro RTX 6000, 24 GB) |
| OS | Linux |
| CUDA | 12.8 |
| Python | 3.10 (RST), 3.12 (Responder) |
| Libraries | PyTorch 2.8.0, NeMo 2.7.1, Transformers 4.49.0 (RST) / 5.12.1 (Responder), nltk, rouge-score |
| Simulation | SoundSpaces 2.0, Habitat-Lab v0.2.2 (audio-enabled Habitat-Sim) |

The NeMo (RST) and Qwen (Responder) stacks need different Transformers versions and must be installed in separate environments.

## Method

**Data.** Group-structured dialogue scripts with persona-grounded speech and listener backchannels are synthesized, then rendered in 3D scenes by a directional simulator that models head-and-torso radiation (HATS) to produce binaural audio for each listener. Real recordings (AMI, EasyCom, EgoCom) are re-curated into the same RST schema.

**Sitformer** follows a *perceive-then-respond* design: perception runs continuously over the audio and builds a compact text RST; the Responder is invoked only when the user asks a question.

- **Perceiver.** Built on Streaming Sortformer (chunk-streaming diarization with four speaker slots). A binaural adaptor in front of the mel front-end combines a mono `(L+R)/2` pathway with interaural level- and phase-difference pathways, ramped in gradually so the pretrained encoder is undisturbed. Two lightweight heads are added per slot: SELF (is this slot the wearer?) and an 8-bin azimuth classifier (DOA). Training objective: `L = L_ATS + L_PIL + λ_self·L_self + λ_DOA·L_DOA`.
- **Transcription.** Multi-talker Parakeet transcribes the diarized speaker activity, used as-is without fine-tuning.
- **RST.** Timestamped speaker turns, serialized as `<id=ego s=10.1 e=15.3>That makes me think...` (`id` = speaker slot, `ego` = wearer; `s`/`e` = start/end in seconds). DOA is predicted but not written into the RST text.
- **Responder.** Qwen3.5-4B (language pathway only), zero-shot, reads the RST and the question to produce an answer (greedy decoding, thinking disabled).

**Core files and directories**

| Path | Role |
| --- | --- |
| `sitformer/src/sitformer/perceiver.py` | Audio perception: speaker activity, wearer identity, direction |
| `sitformer/src/sitformer/_internal/binaural.py` | Binaural Sortformer with speaker, direction and wearer heads |
| `sitformer/src/sitformer/asr.py`, `_internal/streaming_asr.py` | Parakeet transcription from soft speaker activity |
| `sitformer/src/sitformer/rst.py` | RST records, serialization (JSON/XML/prompt) and query-time views |
| `sitformer/src/sitformer/responder.py` | On-demand text response over an RST |
| `sitformer/src/sitformer/pipeline.py` | `Sitformer` class: composes perception, transcription and response |
| `sitformer/src/sitformer/infer.py`, `answer_qwen.py` | CLIs `sitformer-infer` and `sitformer-answer` |
| `sitformer/examples/download_base.py` | Downloads the Streaming Sortformer base checkpoint |
| `bench/score.py` | SitCom-Bench metrics (accuracy, BLEU-1, ROUGE-L) per column |
| `bench/evaluate.py` | Runs a user adapter `predict(item)` over benchmark clips |
| `simulate/hats/` | HATS material table, prerequisite check, single-pair render check |
| `simulate/pipeline/` | Scene generation, anchor-pool pre-pass, IR extraction |
| `simulate/core/` | Habitat-Sim wrapper, speaker models, position sampling, visibility |
| `simulate/data/hats/` | Four HATS meshes (acoustic and lightweight) and object configs |

## Installation / Usage

Run all commands from the repository root. Audio inference needs the trained Sitformer bundle placed under `models/sitformer-rst/` (`model.safetensors`, `config.json`, `backbone_config.yaml`, `checksums.json`); see [model guide](models.md).

**Install (audio → RST)**

```bash
conda create -n sitformer-rst python=3.10 -y
conda activate sitformer-rst
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './sitformer[runtime]'
```

**Install (RST → answer)**

```bash
conda create -n sitformer-qwen python=3.12 -y
conda activate sitformer-qwen
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './sitformer[qwen]'
```

**Listen: 16 kHz stereo audio → RST**

```bash
conda activate sitformer-rst
python sitformer/examples/download_base.py --output-dir models/base
sitformer-infer \
  --model models/sitformer-rst --audio data/example.wav \
  --base-nemo models/base/diar_streaming_sortformer_4spk-v2.1.nemo \
  --device cuda --transcribe --output-dir outputs/example
```

**Ask: RST + question → answer**

```bash
conda activate sitformer-qwen
sitformer-answer \
  --rst outputs/example/rst.json \
  --question "What did the speakers agree to do next?" \
  --output outputs/example/answer.json
```

**Benchmark: run a model and score it**

```bash
python -m pip install -r bench/requirements.txt
python -m bench.evaluate \
  --benchmark /path/to/bench/public --audio-root /path/to/bench \
  --adapter my_adapter:predict --output predictions.jsonl
python -m bench.score \
  --benchmark /path/to/bench/public \
  --predictions predictions.jsonl --output scores.json
```

**Simulation: HATS render check and IR extraction** (simulation environment, MP3D scene assets under `simulate/data/mp3d/`)

```bash
sha256sum -c simulate/hats/meshes.sha256
curl -fL https://raw.githubusercontent.com/facebookresearch/rlr-audio-propagation/4ead9e10aa7adf6c6cf837f73a849c24d232465e/RLRAudioPropagationPkg/data/mp3d_material_config.json -o simulate/data/mp3d_material_base.json
python -m simulate.hats.materials simulate/data/mp3d_material_base.json
python -m simulate.hats.check --scene-id 17DRP5sb8fy
python -m simulate.hats.render_pair --scene-id 17DRP5sb8fy --output outputs/hats-pair.wav

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SITCOM_DATA_ROOT="$PWD/outputs/simulation"
python -m simulate.pipeline.extract_ir 17DRP5sb8fy \
  --n-speakers 4 --n-renders 1 --ir-mode full --seed 0
```

## Evaluation / Results

**RST protocol.** Held-out SitCom test split covering synthetic data and three real corpora (AMI, EgoCom, EasyCom). Each component is scored independently: direction by Earth Mover's Distance over the 8-bin azimuth distribution (EMD, °, ↓); wearer identification by F1 (%, ↑); diarization by DER (%, ↓); ASR by cpWER (%, ↓). All methods use multi-talker Parakeet for ASR.

| Method (All split) | Spatial EMD ↓ | Self F1 ↑ | DER ↓ | cpWER ↓ |
| --- | --- | --- | --- | --- |
| pyannote | – | – | 49.91 | 60.98 |
| Sortformer | – | – | 45.46 | 57.48 |
| Streaming Sortformer | – | – | 44.08 | **57.43** |
| **Sitformer** | **39.32** | **84.57** | **25.17** | 60.87 |

**SitCom-Bench protocol.** Inputs are the binaural audio clips; in-the-moment questions use clips cut at the question time. Multiple-choice categories (Retrieval, Reasoning, Identity, Prospective) are scored by accuracy, Utterance recall by BLEU-1, and Summarization by ROUGE-L F1. **General** averages Retrieval and Reasoning; **In-the-moment** averages Identity, Utterance, Summarize and Prospective. All scores are in [0, 1] (↑).

| Model | Retrieval | Reasoning | General | Identity | Utterance | Summarize | Prospective | In-the-moment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini 3.1 Pro | 0.674 | 0.811 | 0.743 | 0.431 | 0.162 | 0.118 | 0.590 | 0.325 |
| Qwen3-Omni (30B) | 0.466 | 0.467 | 0.466 | 0.431 | 0.211 | 0.220 | 0.535 | 0.349 |
| Audio Flamingo Next (7B) | 0.445 | 0.418 | 0.431 | 0.234 | 0.114 | 0.161 | 0.538 | 0.262 |
| **Sitformer (4B)** | 0.491 | 0.442 | 0.466 | 0.395 | 0.183 | 0.193 | 0.601 | 0.343 |

Sitformer lowers DER from 44.08% to 25.17% against the best off-the-shelf pipeline and adds direction and wearer prediction. On SitCom-Bench it matches the strongest open audio-LLM on general comprehension and is close to frontier models on in-the-moment querying, which stays hard for every model.

## Limitations

SitCom uses audio as its only input; visual cues such as gaze, lip movement and head pose could complement it and are left to future work.
The corpus currently relies on English-language personas and voices, which can be swapped without changing the pipeline.
In-the-moment queries could be issued through non-verbal triggers (e.g., wearable controls or gestures), but validating them requires device integration beyond the current scope.

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT (N10250156),
Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No.RS-2019-II191082, No.RS-2025-25442338),
and partly supported by Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) and Korea Evaluation Institute of Industrial Technology (KEIT) grant funded by the Korea government (MOTIE) (No.RS-2026-25524173).
This research was conducted as part of the Sovereign AI Foundation Model Project (Data Track), organized by the Ministry of Science and ICT (MSIT) and supported by the National Information Society Agency (NIA), S.Korea.
