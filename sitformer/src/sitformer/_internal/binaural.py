"""Binaural Sortformer inference with speaker, direction and wearer heads."""

import torch
from torch import nn
from torch.nn import functional as F


class BinauralAdaptor(nn.Module):
    def __init__(
        self, mel_bins=128, n_fft=512, hop_length=160, hidden=256, kernel_size=5
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freq = n_fft // 2 + 1
        self.mel_bins = mel_bins
        self.pad = kernel_size - 1
        self.register_buffer(
            "mel_fb", torch.zeros(mel_bins, self.n_freq), persistent=False
        )
        self.ipd_conv = nn.Sequential(
            nn.Conv1d(2 * mel_bins, hidden, kernel_size),
            nn.GELU(),
            nn.Conv1d(hidden, mel_bins, 1),
        )
        self.ipd_gate = nn.Parameter(torch.tensor(0.0))
        self.ild_conv = nn.Sequential(
            nn.Conv1d(mel_bins, mel_bins, kernel_size, groups=mel_bins),
            nn.GELU(),
            nn.Conv1d(mel_bins, mel_bins, 1),
        )
        self.ild_gate = nn.Parameter(torch.tensor(-2.0))

    def set_mel_filterbank(self, mel_filters):
        """Initialize the nonpersistent STFT-to-mel projection."""
        if mel_filters.shape[0] > mel_filters.shape[1]:
            mel_filters = mel_filters.T
        if mel_filters.shape[1] == self.n_freq:
            if mel_filters.shape[0] != self.mel_bins:
                raise ValueError(
                    f"Expected {self.mel_bins} mel bins, got {mel_filters.shape}"
                )
            self.mel_fb.copy_(mel_filters)
        else:
            import librosa

            filters = librosa.filters.mel(
                sr=16000,
                n_fft=self.n_fft,
                n_mels=self.mel_bins,
                fmin=0,
                fmax=8000,
            )
            self.mel_fb.copy_(torch.from_numpy(filters).to(mel_filters.dtype))

    def forward(self, mel_L, mel_R, audio_L, audio_R):
        mono = (mel_L + mel_R) / 2
        ild_feat = self.ild_conv(F.pad(mel_L - mel_R, (self.pad, 0)))
        output = mono + torch.sigmoid(self.ild_gate) * ild_feat
        window = torch.hann_window(
            self.n_fft, device=audio_L.device, dtype=audio_L.dtype
        )
        stft_L = torch.stft(
            audio_L,
            self.n_fft,
            self.hop_length,
            window=window,
            center=True,
            return_complex=True,
        )
        stft_R = torch.stft(
            audio_R,
            self.n_fft,
            self.hop_length,
            window=window,
            center=True,
            return_complex=True,
        )
        ipd = torch.angle(stft_R) - torch.angle(stft_L)
        cos_ipd = torch.matmul(self.mel_fb, torch.cos(ipd))
        sin_ipd = torch.matmul(self.mel_fb, torch.sin(ipd))
        length = mel_L.shape[-1]
        cos_ipd, sin_ipd = cos_ipd[:, :, :length], sin_ipd[:, :, :length]
        if cos_ipd.shape[-1] < length:
            padding = (0, length - cos_ipd.shape[-1])
            cos_ipd, sin_ipd = F.pad(cos_ipd, padding), F.pad(sin_ipd, padding)
        ipd_feat = self.ipd_conv(
            F.pad(torch.cat([cos_ipd, sin_ipd], dim=1), (self.pad, 0))
        )
        return output + torch.sigmoid(self.ipd_gate) * ipd_feat


class BinauralSortformer(nn.Module):
    def __init__(self, sortformer_model, adaptor_hidden=256, adaptor_kernel=5):
        super().__init__()
        self.sortformer = sortformer_model
        self.adaptor = BinauralAdaptor(
            mel_bins=int(sortformer_model.cfg.preprocessor.features),
            hidden=adaptor_hidden,
            kernel_size=adaptor_kernel,
        )
        embed_dim = int(sortformer_model.sortformer_modules.hidden_size)
        self.frame_doa_head = nn.Linear(embed_dim, 8)
        self.slot_self_head = nn.Linear(embed_dim, 4)
        self._transformer_hidden_chunks = []
        self._transformer_hidden_cache = None
        self._transformer_hook_handle = (
            sortformer_model.transformer_encoder.register_forward_hook(
                self._cache_transformer_output,
            )
        )
        for parameter in self.sortformer.parameters():
            parameter.requires_grad = False

    @property
    def frame_duration_ms(self):
        return float(self.sortformer.cfg.preprocessor.window_stride) * 1000 * 8

    def _cache_transformer_output(self, module, args, output):
        self._transformer_hidden_chunks.append(
            output[0] if isinstance(output, tuple) else output
        )
        return output

    def _reset_transformer_hidden_cache(self):
        self._transformer_hidden_chunks = []
        self._transformer_hidden_cache = None

    def forward(self, audio_L, audio_R, audio_length):
        """Return activity [B,T,4], DOA [B,T,8] and SELF [B,T,4]."""
        self._reset_transformer_hidden_cache()
        mel_L, mel_len = self.sortformer.preprocessor(
            input_signal=audio_L, length=audio_length
        )
        mel_R, _ = self.sortformer.preprocessor(
            input_signal=audio_R, length=audio_length
        )
        signal = self.adaptor(mel_L, mel_R, audio_L, audio_R)
        signal = signal[:, :, : mel_len.max()]
        mel_len = mel_len.to(signal.device)
        if next(self.sortformer.parameters()).device != signal.device:
            self.sortformer.to(signal.device)
        # Lightning may retain a stale device after loading on CPU.
        self.sortformer._device = signal.device
        preds = self.sortformer.forward_streaming(
            processed_signal=signal,
            processed_signal_length=mel_len,
        )
        chunks = self._transformer_hidden_chunks
        if not chunks:
            raise RuntimeError("Sortformer did not emit transformer features")
        hidden = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
        # NeMo pads the final chunk but truncates its activity predictions.
        hidden = hidden[:, : preds.shape[1], :]
        self._transformer_hidden_cache = hidden
        return preds, self.frame_doa_head(hidden), self.slot_self_head(hidden)
