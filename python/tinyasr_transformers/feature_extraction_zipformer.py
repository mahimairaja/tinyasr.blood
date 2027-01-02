"""Feature extractor of the Zipformer2 transducer (TinyASR): Kaldi log-mel filterbank, computed as TinyASR does it."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from transformers import BatchFeature, SequenceFeatureExtractor

LEN, SHIFT, NFFT = 400, 160, 512


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _povey_window():
    i = np.arange(LEN, dtype=np.float64)
    return ((0.5 - 0.5 * np.cos(2.0 * math.pi * i / (LEN - 1))) ** 0.85).astype(np.float32)


def _mel_banks(num_mel_bins, sampling_rate, low=20.0, high=-400.0):
    """num_mel_bins x 256 triangular weights over FFT bins 0..255 (the Nyquist bin is not used)."""
    lo, hi = _mel(low), _mel(sampling_rate / 2 + high)
    delta = (hi - lo) / (num_mel_bins + 1)
    m = _mel(np.arange(NFFT // 2, dtype=np.float64) * sampling_rate / NFFT)
    banks = np.zeros((num_mel_bins, NFFT // 2), dtype=np.float32)
    for b in range(num_mel_bins):
        left, centre, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
        inside = (m > left) & (m < right)
        w = np.where(m <= centre, (m - left) / (centre - left), (right - m) / (right - centre))
        banks[b] = np.where(inside, w, 0.0).astype(np.float32)
    return banks


class ZipformerFeatureExtractor(SequenceFeatureExtractor):
    """Log-mel filterbank of TinyASR: 25 ms povey window every 10 ms, DC offset removed, pre-emphasis 0.97, 512-point
    power spectrum, 80 mel bins between 20 Hz and 7600 Hz, no dither, frames centred on sample 160 i + 80 with the
    signal mirrored past either end. Long audio is cut into pieces of `chunk_samples` samples (20 s), each encoded on
    its own, as TinyASR does; pieces shorter than `min_chunk_frames` frames are dropped.

    Returns `input_features` (pieces x frames x 80, zero padded), `attention_mask` (pieces x frames) and
    `piece_counts` (pieces of each input)."""

    model_input_names = ["input_features", "attention_mask", "piece_counts"]  # noqa: RUF012 (Transformers declares it a list)

    def __init__(
        self,
        feature_size: int = 80,
        sampling_rate: int = 16000,
        padding_value: float = 0.0,
        chunk_samples: int = 320000,
        min_chunk_frames: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        self.chunk_samples = chunk_samples
        self.min_chunk_frames = min_chunk_frames
        self._window = _povey_window()
        self._banks = _mel_banks(feature_size, sampling_rate)

    def to_dict(self) -> dict[str, Any]:
        # The window and mel banks are computed from the settings, so they are not saved.
        out = super().to_dict()
        out.pop("_window", None)
        out.pop("_banks", None)
        return out

    def fbank(self, x: np.ndarray | Sequence[float]) -> np.ndarray:
        """Frames x 80 log-mel features of one waveform (float32, -1..1)."""
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        t = (n + SHIFT // 2) // SHIFT
        if t == 0:
            return np.zeros((0, self.feature_size), dtype=np.float32)
        s = np.arange(t)[:, None] * SHIFT + 80 - 200 + np.arange(LEN)[None, :]
        # mirror past either end, repeatedly, as the reference does
        while True:
            lo, hi = s < 0, s >= n
            if not (lo.any() or hi.any()):
                break
            s = np.where(lo, -s - 1, np.where(hi, 2 * n - 1 - s, s))
        w = x[s]
        w = w - w.sum(axis=1, keepdims=True, dtype=np.float32) / np.float32(400.0)
        w = np.concatenate([w[:, :1] - np.float32(0.97) * w[:, :1], w[:, 1:] - np.float32(0.97) * w[:, :-1]], axis=1)
        w = w * self._window
        spec = np.fft.rfft(w.astype(np.float64), n=NFFT, axis=1)[:, : NFFT // 2]
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        e = power @ self._banks.T
        return np.log(np.maximum(e, np.finfo(np.float32).eps)).astype(np.float32)

    def pieces(self, x: np.ndarray) -> list[np.ndarray]:
        """The fbank features of each piece of one waveform."""
        out = []
        for s0 in range(0, len(x), self.chunk_samples):
            f = self.fbank(x[s0 : s0 + self.chunk_samples])
            if f.shape[0] >= self.min_chunk_frames:
                out.append(f)
        return out

    def __call__(
        self,
        raw_speech: np.ndarray | Sequence[float] | Sequence[np.ndarray] | Sequence[Sequence[float]],
        sampling_rate: int | None = None,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"The model expects audio at {self.sampling_rate} Hz, got {sampling_rate} Hz.")
        if (
            isinstance(raw_speech, np.ndarray)
            and raw_speech.ndim == 1
            or (isinstance(raw_speech, (list, tuple)) and len(raw_speech) and np.isscalar(raw_speech[0]))
        ):
            inputs = [raw_speech]
        else:
            inputs = raw_speech
        feats, counts = [], []
        for x in inputs:
            p = self.pieces(np.asarray(x, dtype=np.float32))
            feats.extend(p)
            counts.append(len(p))
        t = max((f.shape[0] for f in feats), default=0)
        batch = np.full((len(feats), t, self.feature_size), self.padding_value, dtype=np.float32)
        mask = np.zeros((len(feats), t), dtype=np.int32)
        for i, f in enumerate(feats):
            batch[i, : f.shape[0]] = f
            mask[i, : f.shape[0]] = 1
        data = {"input_features": batch, "attention_mask": mask, "piece_counts": np.array(counts, dtype=np.int64)}
        return BatchFeature(data, tensor_type=return_tensors)
