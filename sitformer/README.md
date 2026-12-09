# Sitformer

**Binaural audio → Rich Situated Transcription → answers.**

## Installation

Use Linux with an NVIDIA GPU and a CUDA 12.8-compatible driver. Run from the
repository root. NeMo and Qwen require separate Transformers versions.

### Audio → RST

```bash
conda create -n sitformer-rst python=3.10 -y
conda activate sitformer-rst
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './sitformer[runtime]'
```

### RST → answer

```bash
conda create -n sitformer-qwen python=3.12 -y
conda activate sitformer-qwen
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './sitformer[qwen]'
```

Install FFmpeg, libsndfile and C/C++ build tools if required by your platform.
The runtime pins NeMo 2.7.1 / Transformers 4.49.0; the Qwen environment uses
Transformers 5.12.1. Do not install both extras in the same environment.

## Run

Prepare the [Sitformer model bundle](../docs/models.md) and a finite **16 kHz
stereo [left, right]** recording with at least 512 samples. Resample explicitly
if needed; the CLI does not crop, normalize, downmix or duplicate channels.

```bash
conda activate sitformer-rst
python sitformer/examples/download_base.py --output-dir models/base
sitformer-infer \
  --model models/sitformer-rst --audio data/example.wav \
  --base-nemo models/base/diar_streaming_sortformer_4spk-v2.1.nemo \
  --device cuda --transcribe --output-dir outputs/example

conda activate sitformer-qwen
sitformer-answer \
  --rst outputs/example/rst.json \
  --question "What did the speakers agree to do next?" \
  --output outputs/example/answer.json
```

Use new output paths for each run. Outputs are not overwritten.

| Output | Contents |
| --- | --- |
| `rst.json`, `rst.xml` | Timestamped turns and predicted wearer identity |
| `preds.npz` | Speaker activity probabilities, [T, 4] |
| `slot_self.npz` | Wearer logits, [T, 4] |
| `frame_doa.npz` | Direction logits, [T, 8] |
| `answer.json` | Generated answer, model revision and generation metadata |

SELF determines which speaker is `ego`. DOA is not serialized into the RST.
ASR uses FP32, one recording per call, and a 2 s sentence break.
Qwen3.5-4B uses greedy decoding with thinking disabled and up to 160 new tokens.

## Python API

In the RST environment:

```python
from sitformer import Sitformer, ParakeetASR

assistant = Sitformer.from_pretrained(
    "models/sitformer-rst",
    device="cuda",
    transcriber=ParakeetASR("models/base/diar_streaming_sortformer_4spk-v2.1.nemo"),
)
rst = assistant.transcribe_file("data/example.wav", output_dir="outputs/python-example")
print(rst.to_prompt())
```

`Perceiver` exposes perception alone; `RST` supports serialization and text
views; `Responder` accepts a text-generation callable or configured chat client.

## Usage notes

- This API processes recordings, not persistent microphone streams. Speaker
  slots are scoped to one recording; do not call the same Perceiver concurrently.
- An RST time filter does not undo future audio context. Use the supplied
  question-time clips for in-the-moment benchmark evaluation.
- The Qwen example prompt is not the paper's benchmark prompt.
- Initial model downloads need network access. After caching, use
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
- Record and process conversations with appropriate consent. A remote chat
  client sends the transcript to its configured endpoint.

See [model requirements](../docs/models.md) and [third-party notices](THIRD_PARTY.md).
