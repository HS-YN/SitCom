"""Audio perception only: activity, wearer identity and direction presence."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


class SitformerPerceiver:
    def __init__(self, model, config):
        self.model = model
        self.config = config

    @contextmanager
    def offloaded(self):
        """Temporarily free accelerator memory for the separate ASR subprocess."""
        import torch

        device = next(self.model.parameters()).device
        self.model._reset_transformer_hidden_cache()
        self.model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            yield
        finally:
            self.model.to(device)

    @classmethod
    def from_pretrained(
        cls, model_id_or_path, *, revision=None, device="cpu", local_files_only=False
    ):
        from huggingface_hub import snapshot_download
        from nemo.collections.asr.models import SortformerEncLabelModel
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        from sitformer._internal.binaural import BinauralSortformer

        root = Path(model_id_or_path)
        if not root.is_dir():
            root = Path(
                snapshot_download(
                    str(model_id_or_path),
                    revision=revision,
                    local_files_only=local_files_only,
                    allow_patterns=[
                        "config.json",
                        "backbone_config.yaml",
                        "model.safetensors",
                        "checksums.json",
                    ],
                )
            )
        checks = json.loads((root / "checksums.json").read_text())
        if set(checks) != {"config.json", "backbone_config.yaml", "model.safetensors"}:
            raise ValueError("Incomplete or unexpected model bundle files")
        for name, expected in checks.items():
            h = hashlib.sha256()
            with (root / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                raise ValueError(f"Integrity check failed: {name}")
        config = json.loads((root / "config.json").read_text())
        if (
            config["format_version"] != 1
            or config["architecture"] != "sitformer_perceiver_symmetric"
        ):
            raise ValueError("Unsupported model bundle")
        backbone_cfg = OmegaConf.load(root / "backbone_config.yaml")

        for key in ("train_ds", "validation_ds", "test_ds"):
            backbone_cfg.pop(key, None)
        backbone = SortformerEncLabelModel(cfg=backbone_cfg)
        model_config = config["model"]
        expected = dict(
            adaptor_type="progressive_ipd",
            max_speakers=4,
            doa_aux=True,
            doa_aux_bins=8,
            self_aux=True,
        )
        if any(model_config.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "Expected the four-speaker binaural model with DOA and SELF heads"
            )
        allowed = set(expected) | {
            "adaptor_hidden",
            "adaptor_kernel",
            "freeze_backbone",
            "ipd_warmup_steps",
        }
        if set(model_config) - allowed:
            raise ValueError("Unsupported model configuration")
        model = BinauralSortformer(
            sortformer_model=backbone,
            adaptor_hidden=model_config["adaptor_hidden"],
            adaptor_kernel=model_config["adaptor_kernel"],
        )
        model.load_state_dict(
            load_file(str(root / "model.safetensors"), device="cpu"), strict=True
        )
        model.adaptor.set_mel_filterbank(
            model.sortformer.preprocessor.featurizer.fb.squeeze(0)
        )
        return cls(model.to(device).eval(), config)

    def predict(self, audio, *, sample_rate=16000):
        """Stereo [samples, 2] -> activity [T,4], SELF logits [T,4], DOA logits [T,8]."""
        import torch

        audio = torch.as_tensor(audio, dtype=torch.float32)
        if sample_rate != self.config["sample_rate"]:
            raise ValueError(
                "Expected 16 kHz audio; resample explicitly before inference"
            )
        if audio.ndim != 2 or audio.shape[1] != 2 or audio.shape[0] < 512:
            raise ValueError("Expected at least 512 stereo samples [samples, 2]")
        if not torch.isfinite(audio).all():
            raise ValueError("Audio contains non-finite values")
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            activity, doa, self_logits = self.model(
                audio_L=audio[:, 0].unsqueeze(0).to(device),
                audio_R=audio[:, 1].unsqueeze(0).to(device),
                audio_length=torch.tensor([len(audio)], device=device),
            )
        return {
            k: v.squeeze(0).float().cpu().numpy()
            for k, v in [
                ("activity", activity),
                ("self_logits", self_logits),
                ("doa_logits", doa),
            ]
        }
