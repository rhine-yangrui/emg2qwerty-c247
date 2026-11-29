"""RQ4 (sampling rate): band-limited resampling of the raw EMG.

Used by config/transforms/log_spectrogram_fs*.yaml. Kept in its own module so the
shared emg2qwerty/transforms.py is not modified on this branch.
"""

from dataclasses import dataclass

import torch
import torchaudio


@dataclass
class Resample:
    """Resamples EMG along time (dim 0) from ``orig_freq`` to ``new_freq`` Hz.

    Uses ``torchaudio.functional.resample`` (windowed-sinc interpolation). Its
    low-pass filter at the new Nyquist frequency (new_freq / 2) is the
    anti-aliasing step: content above it is removed instead of folding back into
    the remaining band, so a lower rate really means "less input bandwidth".

    Input (T, ...) -> output (ceil(T * new_freq / orig_freq), ...), same dtype.

    Args:
        orig_freq (int): Sampling rate of the input in Hz. (default: 2000)
        new_freq (int): Target sampling rate in Hz. (default: 2000, identity)
    """

    orig_freq: int = 2000
    new_freq: int = 2000

    def __post_init__(self) -> None:
        assert 0 < self.new_freq <= self.orig_freq, "Resample is for downsampling"

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.new_freq == self.orig_freq:
            return tensor
        x = tensor.movedim(0, -1)  # (T, ...) -> (..., T)
        y = torchaudio.functional.resample(x, self.orig_freq, self.new_freq)
        return y.movedim(-1, 0)  # (..., T') -> (T', ...)
