# Model weights

The trained Sitformer bundle is not currently public. With an author-provided bundle,
place these files under `models/sitformer-rst/`:

```text
model.safetensors
config.json
backbone_config.yaml
checksums.json
```

The bundle includes the fine-tuned backbone and binaural adaptor. Loading verifies
checksums and all checkpoint keys. Supported outputs are four speaker slots,
eight DOA bins and SELF predictions.

## Upstream models

| Component | Model |
| --- | --- |
| ASR integration base | [NVIDIA Streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) |
| Transcription | [NVIDIA multi-talker Parakeet 0.6B](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) |
| Responder | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |

Use `python sitformer/examples/download_base.py --output-dir models/base`
for the ASR integration base. Parakeet and Qwen download on first use.
Revisions are pinned in the code. The upstream Sortformer is **not** a
substitute for the trained Sitformer bundle.

Models retain their upstream licenses. Weights are not included in GitHub.
