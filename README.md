<div align="center">

# SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance

**NeurIPS 2026**

Heeseung Yun<sup>&#42;</sup> · Sehun Lee<sup>&#42;</sup> · Sang Hoon Woo · Yoonji Nam<br>
Sung-Feng Huang · Chao-Han Huck Yang · Gunhee Kim

<sup>*</sup> Equal contribution.

SNU · KAIST · KRAFTON · Georgia Tech · NVIDIA

<p><a href="https://hs-yn.github.io/SitCom/"><img src="docs/assets/badge-project.svg" alt="Project page"></a> <a href="docs/models.md"><img src="docs/assets/badge-models.svg" alt="Model guide"></a> <a href="docs/datasets.md"><img src="docs/assets/badge-data.svg" alt="Hugging Face datasets"></a> <a href="#-quick-start"><img src="docs/assets/badge-start.svg" alt="Quick start"></a></p>

<img src="docs/assets/overview.webp" alt="SitCom: multi-party dialogue, situated questions and a binaural assistant" width="100%">

**An assistant that listens alongside you, and helps when you ask.**

</div>

SitCom studies communication assistance from the listener's perspective:
following overlapping conversations, identifying the wearer's voice, and
answering questions about what was said.

- 🎧 **SitCom:** 15.8k synthetic listener-hours alongside 144 h of re-curated real recordings.
- 💬 **SitCom-Bench:** 4,173 human-validated questions for general comprehension and in-the-moment querying.
- 🤖 **Sitformer:** binaural audio → Rich Situated Transcription (RST) → on-demand answers.

Explore the [datasets and original audio](docs/datasets.md) on Hugging Face, or
[download the HATS meshes](simulate/README.md#setup) to render a new scene.

## 🚀 Quick start

Audio inference requires the [trained Sitformer bundle](docs/models.md), available
from the authors, not included with this clone. If you have the bundle,
[install Sitformer](sitformer/README.md#installation) and run the commands below
from the repository root. The [benchmark scorer](bench/README.md#score-predictions)
and [HATS renderer](simulate/README.md#setup) do not require the model.

### Listen: audio → RST

Supply your own **16 kHz stereo** recording at `data/example.wav`.

```bash
conda activate sitformer-rst
python sitformer/examples/download_base.py --output-dir models/base

sitformer-infer \
  --model models/sitformer-rst \
  --audio data/example.wav \
  --base-nemo models/base/diar_streaming_sortformer_4spk-v2.1.nemo \
  --device cuda --transcribe \
  --output-dir outputs/example
```

### Ask: RST + question → answer

```bash
conda activate sitformer-qwen
sitformer-answer \
  --rst outputs/example/rst.json \
  --question "What did the speakers agree to do next?" \
  --output outputs/example/answer.json
```

The Responder uses **Qwen3.5-4B** locally. It reads the predicted RST only when
asked; it does not rerun audio perception. See the [Python API](sitformer/README.md#python-api)
for integration.

## 🧠 Sitformer

<p align="center"><img src="docs/assets/sitformer.webp" width="560" alt="Binaural Perceiver, Parakeet, RST and Responder architecture"></p>

| Component | Function |
| --- | --- |
| **Perceiver** | Binaural Sortformer with four speaker slots, wearer identification (SELF) and eight direction bins (DOA) |
| **RST** | Timestamped speaker turns transcribed by multi-talker Parakeet; the wearer is labeled `ego` |
| **Responder** | A language model answers questions from the record |

The API processes recordings using chunk-aware inference. It is not a live
microphone service. DOA outputs are saved separately from the RST.

## 🗂️ Data and simulation

<img src="docs/assets/synthesis.webp" width="100%" alt="Dialogue scripts, speech synthesis, spatial rendering and benchmark questions">

| Dataset | Contents |
| --- | --- |
| [SitCom-MPSD](https://huggingface.co/datasets/yhytoto12/SitCom-MPSD) | Scripts from 3,000 conversations, with clean synthesized speech and backchannels |
| [SitCom-Syn](https://huggingface.co/datasets/yhytoto12/SitCom-Syn) | 27,000 spatial render configurations with binaural audio by stage and listener |
| [SitCom-Bench](https://huggingface.co/datasets/yhytoto12/SitCom-Bench) | 4,173 questions, options and references, with audio for the released clips |

See the [dataset guide](docs/datasets.md), [benchmark evaluator](bench/README.md),
and [SoundSpaces 2.0 HATS adapter](simulate/README.md).

## 📁 Code

```text
sitformer/    Perceiver, RST and Responder inference
bench/        SitCom-Bench evaluation and scoring
simulate/     HATS geometry and binaural IR extraction
docs/         Model and dataset guides
```

## 📖 Citation

```bibtex
@inproceedings{yun2026sitcom,
  title     = {SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance},
  author    = {Yun, Heeseung and Lee, Sehun and Woo, Sang Hoon and Nam, Yoonji and Huang, Sung-Feng and Yang, Chao-Han Huck and Kim, Gunhee},
  booktitle = {NeurIPS},
  year      = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). Upstream models and assets retain their own terms.
See [third-party notices](THIRD_PARTY_NOTICES.md).
