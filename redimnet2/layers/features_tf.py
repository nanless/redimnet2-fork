# MIT License
# 
# Copyright (c) 2024 ID R&D, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import windows

from redimnet2.layers.masking import (
    MaskSequential,
    ensure_nonempty,
    frame_mask_from_lengths,
    frame_mask_from_sample_mask,
    mask_mean,
    mask_var,
)

def hz2mel(hz):
    """Convert a value in Hertz to Mels
    :param hz: a value in Hz. This can also be a numpy array, conversion proceeds element-wise.
    :returns: a value in Mels. If an array was passed in, an identical sized array is returned.
    """
    return 2595 * np.log10(1 + hz / 700.)

def mel2hz(mel):
    """Convert a value in Mels to Hertz
    :param mel: a value in Mels. This can also be a numpy array, conversion proceeds element-wise.
    :returns: a value in Hertz. If an array was passed in, an identical sized array is returned.
    """
    return 700 * (10 ** (mel / 2595.0) - 1)

def get_filterbanks(low_freq: int = 20,
                    high_freq: int = 7600,
                    nfilt: int = 80,
                    nfft: int = 512,
                    samplerate: int = 16000,
                    fix_mel_grid: bool = False):
    """Compute a Mel-filterbank. The filters are stored in the rows, the columns correspond
    to fft bins. The filters are returned as an array of size nfilt * (nfft/2 + 1)
    :param nfilt: the number of filters in the filterbank, default 20.
    :param nfft: the FFT size. Default is 512.
    :param samplerate: the samplerate of the signal we are working with. Affects mel spacing.
    :param low_freq: lowest band edge of mel filters, default 0 Hz
    :param high_freq: highest band edge of mel filters, default samplerate/2
    :returns: A numpy array of size nfilt * (nfft/2 + 1) containing filterbank. Each row holds 1 filter.
    """

    # compute points evenly spaced in mels
    lowmel = hz2mel(low_freq)
    highmel = hz2mel(high_freq)
    melpoints = np.linspace(lowmel, highmel, nfilt + 2)
    
    lower_edge_mel = melpoints[:-2].reshape(1, -1)
    center_mel = melpoints[1:-1].reshape(1, -1)
    upper_edge_mel = melpoints[2:].reshape(1, -1)

    if fix_mel_grid:
        # Exact physical DFT bin frequencies k * (samplerate / (2 * nfft)) for k = 0..nfft-1
        # (eliminates the 31.25 Hz Nyquist grid drift from linspace(0, sr/2, nfft)).
        bin_freqs = np.arange(nfft, dtype=np.float64) * (float(samplerate) / float(2 * nfft))
        spectrogram_bins_mel = hz2mel(bin_freqs[1:]).reshape(-1, 1)
    else:
        spectrogram_bins_mel = hz2mel(np.linspace(0, samplerate // 2, nfft))[1:].reshape(-1, 1)

    lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (
        center_mel - lower_edge_mel)
    upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (
        upper_edge_mel - center_mel)

    mel_weights_matrix = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    return np.vstack([np.zeros((1, nfilt)), mel_weights_matrix])[:, :].astype('float32')

class SpectralFeaturesTF(nn.Module):
    # Takes `(inputs, mask)` and returns `(feat, frame_mask)`: this module is
    # where a sample-level mask becomes a frame-level one, so the enclosing
    # `MaskSequential` must not re-zero with the sample-level mask after it.
    mask_aware = True

    def __init__(self,
                 frame_length: int = 400,
                 frame_step: int = 160,
                 fft_length: int = 512,
                 sample_rate: int = 16000,
                 window: str = 'hann',
                 normalize_spectrogram: bool = False,
                 normalize_signal: bool = False,
                 eps: float = 1e-8,
                 mode: str = 'melbanks',
                 low_freq: int = 20,
                 high_freq: int = 7600,
                 num_bins: int = 80,
                 log_mels: bool = True,
                 fft_mode: str = 'abs',
                 sqrt_real_imag: bool = False,
                 return_img: bool = False,
                 fix_mel_grid: bool = False,
                 **kwargs):
        """
        Requirements
        ------------
        input shape must meet the conditions: mod((input.shape[0] - length), shift) == 0
        fft_length >= frame_length

        Parameters
        ------------
        :param frame_length: Length of each segment in # of samples
        :param frame_step: Shift between segments in # of samples
        :param fft_length: number of dft points, if None => fft_length == frame_length
        :param fft_mode: "abs" - amplitude spectrum; "real" - only real part, "imag" - only imag part,
        "complex" - concatenate real and imag part.
        :param kwargs: unuse

        Input
        -----
        input mut have shape: [n_batch, signal_length, 1]

        Returns
        -------
        A keras model that has output shape of
        (None, nfft / 2, n_time) (if type == "abs" || "real" || "imag") or
        (None, nfft / 2, n_frame, 2) (if type = "abs" & `img_dim_ordering() == 'tf').
        (None, nfft / 2, n_frame, 2) (if type = "complex" & `img_dim_ordering() == 'tf').

        number of time point of output spectrogram: n_time = (input.shape[0] - length) / shift + 1
        """
        super().__init__()

        assert mode in ['fft', 'melbanks', 'mfcc', 'complex']
        assert isinstance(frame_length, int) and isinstance(frame_step, int) and isinstance(fft_length, int)

        self.length = frame_length
        self.shift = frame_step
        self.sqrt_real_imag = sqrt_real_imag
        self.normalize_spectrogram = normalize_spectrogram
        self.normalize_signal = normalize_signal
        self.window = window
        self.eps = eps
        if fft_length is None:
            self.nfft = frame_length
        else:
            self.nfft = fft_length

        self.samplerate = sample_rate
        self.features = mode
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.num_bins = num_bins
        
        self.return_img = return_img

        if mode in ['melbanks', 'mfcc']:
            fft_mode = 'abs'
        self.fft_mode = fft_mode
        self.log_mels = log_mels
        self.fix_mel_grid = bool(fix_mel_grid)
        self.build()

    def build(self):
        assert self.nfft >= self.length

        if self.window:
            if self.window == 'hamming':
                self.window = windows.hamming(self.length)
            elif self.window in ['hann', 'hanning']:
                self.window = np.array([0.5 - 0.5 * (np.cos((2 * np.pi * l) / (self.length - 1) )) \
                                        for l in range(self.length)])
            elif self.window == 'sqrt_hann':
                self.window = np.array([0.5 - 0.5 * (np.cos((2 * np.pi * l) / (self.length - 1) )) \
                                        for l in range(self.length)]) ** 0.5
            elif self.window == 'kaiser':
                self.window = windows.kaiser(self.length)
            else:
                self.window = np.ones(self.length)
        self.window = self.window.astype("float32")

        # real kernel
        real_kernel = np.asarray([np.cos(2 * np.pi * np.arange(0, self.nfft) * n / self.nfft)
                                        for n in range(self.nfft)]).astype("float32").T
        self.real_kernel = real_kernel[:self.length, :self.nfft // 2]
        if self.window is not None:
            self.real_kernel *= self.window[:, None]
        self.real_kernel = self.real_kernel[:,None,:]

        # imag kernel
        image_kernel = np.asarray([np.sin(2 * np.pi * np.arange(0, self.nfft) * n / self.nfft)
                                        for n in range(self.nfft)]).astype("float32").T
        self.image_kernel = image_kernel[:self.length, :self.nfft // 2]
        if self.window is not None:
            self.image_kernel *= self.window[:, None]
        self.image_kernel = self.image_kernel[:,None,:]

        self.register_buffer('real_kernel_pt', 
                             torch.from_numpy(self.real_kernel).permute(2,1,0).float())
        self.register_buffer('image_kernel_pt', 
                             torch.from_numpy(self.image_kernel).permute(2,1,0).float())

        if self.features in ['melbanks']:
            linear_to_mel_weight_matrix = get_filterbanks(
                                            nfilt=self.num_bins,
                                            nfft=self.nfft // 2,
                                            samplerate=self.samplerate,
                                            low_freq=self.low_freq,
                                            high_freq=self.high_freq,
                                            fix_mel_grid=self.fix_mel_grid)
            linear_to_mel_weight_matrix = linear_to_mel_weight_matrix[:,:,None]
            self.register_buffer('melbanks_pt', 
                                 torch.from_numpy(linear_to_mel_weight_matrix).permute(1,0,2).float())

    def forward(self, inputs, mask=None):
        # inputs.size() : (bs,1,T)
        dtype = inputs.dtype
        inputs = inputs.float()
        if inputs.ndim == 2:
            inputs = inputs.unsqueeze(1)

        pad = self.shift // 2
        sample_mask = None
        if mask is not None:
            sample_mask = mask.reshape(inputs.size(0), 1, inputs.size(-1)).to(inputs.dtype)

        if self.normalize_signal:
            if sample_mask is None:
                inputs = (inputs - inputs.mean(dim=2, keepdims=True)) /\
                         (inputs.std(dim=2, keepdims=True, unbiased=False) + self.eps)
            else:
                mean = mask_mean(inputs, sample_mask, dim=2)
                var = mask_var(inputs, sample_mask, dim=2, mean=mean)
                inputs = (inputs - mean) / (torch.sqrt(var.clamp_min(0.0)) + self.eps)

        if sample_mask is not None:
            # The invariant the whole masked path relies on: the padded region
            # is exactly zero when it reaches a time-mixing layer.  An earlier
            # `NormalizeAudio` or `NormalizeAudio`-style module leaves the
            # padded samples at a non-zero offset, so re-zero them here.
            inputs = inputs * sample_mask

        real_part = F.conv1d(inputs, self.real_kernel_pt, stride=self.shift, padding=pad)
        imag_part = F.conv1d(inputs, self.image_kernel_pt, stride=self.shift, padding=pad)

        # Frame-level mask, derived from the sample mask with exactly the
        # geometry of the framing convolution.  Positions outside the signal
        # are the convolution's own zero padding, so a frame that reaches them
        # is still valid; see `frame_mask_from_sample_mask`.
        frame_mask = None
        if sample_mask is not None:
            lengths = (sample_mask > 0.5).sum(dim=-1).reshape(-1).long()
            t_out = real_part.size(-1)
            frame_mask = frame_mask_from_lengths(
                lengths, t_out, self.length, self.shift, pad=pad, dtype=torch.float32
            )
            frame_mask = ensure_nonempty(frame_mask)

        if self.features == 'complex':
            return [real_part, imag_part] if frame_mask is None else \
                   ([real_part, imag_part], frame_mask)

        fft = torch.square(real_part) + torch.square(imag_part)
        if self.sqrt_real_imag:
            fft = torch.sqrt(fft)

        feat = fft.clip(self.eps, 1/self.eps)

        if self.fft_mode == 'log':
            feat = torch.log(feat)

        if self.features in ['melbanks']:
            mel_spectrograms = F.conv1d(feat, self.melbanks_pt, stride=1, padding=0)
            mel_spectrograms = mel_spectrograms.clip(self.eps, 1/self.eps)
            if self.log_mels:
                feat = torch.log(mel_spectrograms)
            else:
                feat = mel_spectrograms

        if self.normalize_spectrogram:
            if mask is None:
                feat = (feat - feat.mean(dim=(1, 2), keepdims=True)) /\
                        (feat.std(dim=(1, 2), keepdims=True, unbiased=False) + self.eps)
            else:
                m3 = frame_mask.expand_as(feat)
                mean = mask_mean(feat, m3, dim=(1, 2))
                var = mask_var(feat, m3, dim=(1, 2), mean=mean)
                feat = ((feat - mean) / (torch.sqrt(var.clamp_min(0.0)) + self.eps)) * frame_mask
        if self.return_img:
            feat = feat[:,None,:,:]
        feat = feat.to(dtype)
        if mask is None:
            return feat
        return feat, frame_mask.to(dtype)

class LogSpec(nn.Module):
    def __init__(self,eps:float=1e-10):
        super().__init__()
        self.eps = eps
        
    def forward(self,x):
        return x.clip(self.eps,1e+8).log()
    
class NormalizeAudio(nn.Module):
    """Per-utterance zero-mean unit-variance normalization of the waveform."""
    mask_aware = True

    def __init__(self,eps:float=1e-10):
        super().__init__()
        self.eps = eps

    def forward(self,x,mask=None):
        squeeze = x.ndim == 2
        if squeeze:
            x = x.unsqueeze(1)
        if mask is None:
            x = (x - x.mean(dim=2, keepdims=True)) /\
                     (x.std(dim=2, keepdims=True, unbiased=False) + self.eps)
        else:
            # Statistics come from the real samples only: padding must not
            # change the mean or the standard deviation of the utterance.
            m = mask.reshape(x.size(0), 1, x.size(-1)).to(x.dtype)
            mean = mask_mean(x, m, dim=2)
            var = mask_var(x, m, dim=2, mean=mean)
            x = ((x - mean) / (torch.sqrt(var.clamp_min(0.0)) + self.eps)) * m
        if squeeze:
            x = x.squeeze(1)
        if mask is None:
            return x
        return x, mask

class PreEmphasis(torch.nn.Module):
    mask_aware = True

    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer(
            'flipped_filter', torch.FloatTensor([-self.coef, 1.]).unsqueeze(0).unsqueeze(0)
        )

    def forward(self, x, mask=None):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = F.pad(x, (1, 0), 'reflect')
        x = F.conv1d(x, self.flipped_filter).squeeze(1)
        if mask is None:
            return x
        # The leading sample is built by reflection from real data, not by
        # padding, so the output at every position is computable and the mask
        # passes through unchanged.
        return x, mask

class FbankAug(nn.Module):
    def __init__(self, freq_mask_width = (0, 8), time_mask_width = (0, 10), freq_start_bin=0):
        self.time_mask_width = time_mask_width
        self.freq_mask_width = freq_mask_width
        self.freq_start_bin = freq_start_bin
        super().__init__()

    def mask_along_axis(self, x, dim):
        original_size = x.shape
        batch, fea, time = x.shape
        if dim == 1:
            D = fea
            width_range = self.freq_mask_width
        else:
            D = time
            width_range = self.time_mask_width

        mask_len = torch.randint(width_range[0], width_range[1], (batch, 1), device=x.device).unsqueeze(2)
        mask_pos = torch.randint(self.freq_start_bin, max(1, D - mask_len.max()), (batch, 1), device=x.device).unsqueeze(2)
        arange = torch.arange(D, device=x.device).view(1, 1, -1)
        mask = (mask_pos <= arange) * (arange < (mask_pos + mask_len))
        mask = mask.any(dim=1)

        if dim == 1:
            mask = mask.unsqueeze(2)
        else:
            mask = mask.unsqueeze(1)
            
        x = x.masked_fill_(mask, 0.0)
        return x.view(*original_size)

    def forward(self, x):    
        x = self.mask_along_axis(x, dim=2)
        x = self.mask_along_axis(x, dim=1)
        return x

class MaskedSpecAug(nn.Module):
    """Length-adaptive, mask-aware SpecAugment (zero parameters, zero eval/ONNX impact).

    Only augments utterances whose valid frame count T_valid >= min_valid_frames (default
    100 frames = 1.0s at 10ms hop), and strictly confines both time and frequency masks
    inside [0, T_valid) so padded tail frames remain identically zero.
    """
    mask_aware = True

    def __init__(
        self,
        freq_mask_width=(0, 8),
        time_mask_width=(0, 10),
        num_freq_masks: int = 1,
        num_time_masks: int = 1,
        min_valid_frames: int = 100,
        max_time_mask_ratio: float = 0.15,
        freq_start_bin: int = 0,
    ):
        super().__init__()
        self.freq_mask_width = tuple(freq_mask_width)
        self.time_mask_width = tuple(time_mask_width)
        self.num_freq_masks = int(num_freq_masks)
        self.num_time_masks = int(num_time_masks)
        self.min_valid_frames = int(min_valid_frames)
        self.max_time_mask_ratio = float(max_time_mask_ratio)
        self.freq_start_bin = int(freq_start_bin)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        if not self.training:
            return x
        bsz, n_freq, n_time = x.shape
        f_lo, f_hi = int(self.freq_mask_width[0]), int(self.freq_mask_width[1])
        t_lo, t_hi = int(self.time_mask_width[0]), int(self.time_mask_width[1])
        dev = x.device

        # Fully vectorized GPU mask generation (zero per-sample .item() GPU->CPU syncs)
        if mask is not None:
            t_valid = (mask.reshape(bsz, n_time) > 0.5).sum(dim=-1).long()
        else:
            t_valid = torch.full((bsz,), n_time, device=dev, dtype=torch.long)

        eligible = t_valid >= self.min_valid_frames  # (B,)
        t_arange = torch.arange(n_time, device=dev, dtype=torch.long).view(1, 1, n_time)
        t_drop = torch.zeros((bsz, 1, n_time), device=dev, dtype=torch.bool)

        if t_hi > t_lo and self.num_time_masks > 0:
            max_tw = torch.floor(t_valid.float() * self.max_time_mask_ratio).long().clamp(min=1, max=t_hi)
            t_act = eligible & (max_tw > t_lo)
            t_span = (max_tw - t_lo + 1).clamp_min(1).float()
            for _ in range(self.num_time_masks):
                u_len = torch.rand((bsz,), device=dev)
                t_len = (t_lo + torch.floor(u_len * t_span).long()).minimum(max_tw)
                t_ok = t_act & (t_len > 0) & (t_len < t_valid)
                pos_max = (t_valid - t_len).clamp_min(0)
                u_pos = torch.rand((bsz,), device=dev)
                t_pos = torch.floor(u_pos * (pos_max + 1).float()).long().minimum(pos_max)
                cur_t = (
                    t_ok.view(bsz, 1, 1)
                    & (t_arange >= t_pos.view(bsz, 1, 1))
                    & (t_arange < (t_pos + t_len).view(bsz, 1, 1))
                )
                t_drop |= cur_t

        f_drop = torch.zeros((bsz, n_freq, 1), device=dev, dtype=torch.bool)
        max_fw = min(f_hi, max(0, n_freq - self.freq_start_bin))
        if max_fw > f_lo and self.num_freq_masks > 0:
            f_arange = torch.arange(n_freq, device=dev, dtype=torch.long).view(1, n_freq, 1)
            for _ in range(self.num_freq_masks):
                f_len = torch.randint(f_lo, max_fw + 1, (bsz,), device=dev, dtype=torch.long)
                f_ok = eligible & (f_len > 0) & ((self.freq_start_bin + f_len) <= n_freq)
                f_pos_max = (n_freq - f_len).clamp_min(self.freq_start_bin)
                f_pos_span = (f_pos_max - self.freq_start_bin + 1).clamp_min(1).float()
                u_f = torch.rand((bsz,), device=dev)
                f_pos = (self.freq_start_bin + torch.floor(u_f * f_pos_span).long()).minimum(f_pos_max)
                cur_f = (
                    f_ok.view(bsz, 1, 1)
                    & (f_arange >= f_pos.view(bsz, 1, 1))
                    & (f_arange < (f_pos + f_len).view(bsz, 1, 1))
                )
                f_drop |= cur_f

        valid_t = t_arange < t_valid.view(bsz, 1, 1)
        out = x.masked_fill(t_drop | (f_drop & valid_t), 0.0)
        if mask is not None:
            out = out * mask.to(out.dtype)
        return out


class TFMelBanks(nn.Module):
    def __init__(self, 
        sample_rate=16000, 
        n_fft=512, 
        win_length=400, 
        hop_length=160,
        f_min = 20, 
        f_max = 7600, 
        n_mels = 80, 
        do_spec_aug=False,
        norm_signal=False,
        do_preemph=True,
        freq_start_bin = 0,
        freq_mask_width = (0, 8), 
        time_mask_width = (0, 10),
        eps = 1e-8,
        fix_mel_grid: bool = False,
        gated_cmn: bool = False,
        cmn_half_frames: float = 40.0,
        cmn_min_frames = None,
        cmn_global_mean = None,
        cmn_learnable_mean: bool = True,
    ):
        super().__init__()
        self._kernel_length = win_length
        self._hop = hop_length
        self.n_mels = int(n_mels)
        self.fix_mel_grid = bool(fix_mel_grid)
        self.gated_cmn = bool(gated_cmn)
        if cmn_min_frames is not None:
            cmn_half_frames = float(cmn_min_frames)
        self.cmn_half_frames = float(cmn_half_frames)
        self.cmn_learnable_mean = bool(cmn_learnable_mean)
        self.torchfbank = MaskSequential(
            NormalizeAudio(eps) if norm_signal else nn.Identity(),
            PreEmphasis() if do_preemph else nn.Identity(),
            
            SpectralFeaturesTF(
                frame_length = win_length,
                frame_step = hop_length,
                fft_length = n_fft,
                sample_rate = sample_rate,
                window = 'hamming',
                normalize_spectrogram = False,
                normalize_signal = False,
                eps = eps,
                mode = 'melbanks',
                low_freq = f_min,
                high_freq = f_max,
                num_bins = n_mels,
                log_mels = False,
                fft_mode = 'abs',
                sqrt_real_imag = False,
                return_img = False,
                fix_mel_grid = self.fix_mel_grid,
            )
        )
        self.eps = eps
        if self.gated_cmn:
            if cmn_global_mean is not None:
                init_vec = torch.as_tensor(cmn_global_mean, dtype=torch.float32).reshape(1, self.n_mels, 1)
            else:
                init_vec = torch.zeros(1, self.n_mels, 1, dtype=torch.float32)
            if self.cmn_learnable_mean:
                self.cmn_global_mean = nn.Parameter(init_vec)
            else:
                self.register_buffer("cmn_global_mean", init_vec)
        if do_spec_aug:
            self.specaug = FbankAug(
                freq_start_bin=freq_start_bin,
                freq_mask_width=freq_mask_width,
                time_mask_width=time_mask_width) # Spec augmentation
        else:
            self.specaug = nn.Identity()

    @torch.no_grad()
    def init_cmn_global_mean_(self, mean_vec: torch.Tensor) -> None:
        """Initialize gated CMN global log-mel mean from real speech statistics."""
        if not self.gated_cmn:
            return
        v = torch.as_tensor(mean_vec, dtype=self.cmn_global_mean.dtype, device=self.cmn_global_mean.device)
        self.cmn_global_mean.copy_(v.reshape(1, self.n_mels, 1))

    @torch.no_grad()
    def raw_log_mel(self, x: torch.Tensor, mask=None):
        """Compute pre-CMN log-mel features (for estimating real speech global mean)."""
        x = x.float()
        with torch.amp.autocast(x.device.type, enabled=False):
            if mask is None:
                return (self.torchfbank(x) + self.eps).log()
            feat, fmask = self.torchfbank(x, mask)
            return torch.log(feat + self.eps) * fmask, fmask

    def forward(self, x, mask=None):
        xdtype = x.dtype
        x = x.float()
        base_mask = mask
        if not self.gated_cmn:
            with torch.no_grad():
                with torch.amp.autocast(x.device.type, enabled=False):
                    if mask is None:
                        x = self.torchfbank(x)+self.eps
                        x = x.log()
                        x = x - torch.mean(x, dim=-1, keepdim=True)
                    else:
                        x, mask = self.torchfbank(x, mask)
                        # Re-zero the padded frames: the per-bin mean subtraction
                        # below leaves them at a non-zero offset, and the backbone's
                        # stem convolves over the time axis, so a non-zero padded
                        # region would leak into the real frames.
                        x = torch.log(x + self.eps) * mask
                        # Per-frequency-bin mean over the real frames only.  Doing
                        # it after the log (rather than inside the front end)
                        # reproduces the reference arithmetic exactly.
                        x = (x - mask_mean(x, mask, dim=-1)) * mask
                    if self.training:
                        if getattr(self.specaug, "mask_aware", False):
                            x = self.specaug(x, mask)
                        else:
                            x = self.specaug(x)
        else:
            # Gated CMN: gate = T / (T + T_half), blending utterance mean with
            # learnable/running global log-mel mean so short utterances (<0.5s)
            # retain static vowel formant envelopes while >=3s stays near-CMN.
            with torch.no_grad():
                with torch.amp.autocast(x.device.type, enabled=False):
                    if mask is None:
                        x = (self.torchfbank(x) + self.eps).log()
                    else:
                        x, mask = self.torchfbank(x, mask)
                        x = torch.log(x + self.eps) * mask
            with torch.amp.autocast(x.device.type, enabled=False):
                if mask is None:
                    utt_mean = torch.mean(x, dim=-1, keepdim=True)
                    # Dynamic ONNX-safe frame count tensor (B, 1, 1) without baking T
                    t_frames = (x[:, :1, :] * 0.0 + 1.0).sum(dim=-1, keepdim=True)
                    gate = t_frames / (t_frames + self.cmn_half_frames)
                    eff_mean = gate * utt_mean + (1.0 - gate) * self.cmn_global_mean.float()
                    x = x - eff_mean
                else:
                    utt_mean = mask_mean(x, mask, dim=-1)
                    t_frames = (mask > 0.5).to(x.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)
                    gate = t_frames / (t_frames + self.cmn_half_frames)
                    eff_mean = gate * utt_mean + (1.0 - gate) * self.cmn_global_mean.float()
                    x = (x - eff_mean) * mask
                if self.training:
                    if getattr(self.specaug, "mask_aware", False):
                        x = self.specaug(x, mask)
                    else:
                        x = self.specaug(x)
        x = x.to(xdtype)
        if base_mask is None:
            return x
        # `self.specaug` (if enabled) shortens or zeros frames but never changes
        # the frame count, so the frame mask stays valid.
        return x, mask.to(xdtype)

class TFSpectrogram(nn.Module):
    def __init__(self, 
        sample_rate=16000, 
        n_fft=512, 
        win_length=400, 
        hop_length=160,
        f_min = 20, 
        f_max = 7600, 
        n_mels = 80, 
        window = 'hamming',
        normalize_spectrogram = False,
        normalize_signal = False,
        mode = 'fft',
        fft_mode = 'abs',
        pool_freqs = (2,1),
                 
        do_spec_aug=False,
        norm_signal=False,
        do_preemph=True,
                 
        freq_start_bin = 0,
        num_apply_spec_aug = 1,
        freq_mask_width = (0, 8), 
        time_mask_width = (0, 10),
        eps = 1e-8
    ):
        super(TFSpectrogram, self).__init__()
        self.num_apply_spec_aug = num_apply_spec_aug
        self._kernel_length = win_length
        self._hop = hop_length
        self.spectrogram = MaskSequential(
            NormalizeAudio() if norm_signal else nn.Identity(),            
            PreEmphasis() if do_preemph else nn.Identity(),            
            
            SpectralFeaturesTF(
                frame_length = win_length,
                frame_step = hop_length,
                fft_length = n_fft,
                sample_rate = sample_rate,
                window = window,
                eps = eps,
                mode = mode,
                low_freq = f_min,
                high_freq = f_max,
                num_bins = n_mels,

                normalize_spectrogram = False,
                normalize_signal = False,
                
                fft_mode = 'abs',
                log_mels = False,
                sqrt_real_imag = False,
                return_img = False,
            )
        )
        
        if pool_freqs is not None:
            self.pool_freq = nn.AvgPool2d(pool_freqs, stride=pool_freqs)
        else:
            self.pool_freq = nn.Identity()
            
        self.eps = eps
        if do_spec_aug:
            self.specaug = FbankAug(
                freq_start_bin=freq_start_bin,
                freq_mask_width=freq_mask_width,
                time_mask_width=time_mask_width) # Spec augmentation
        else:
            self.specaug = nn.Identity()

    def forward(self, x, mask=None):
        xdtype = x.dtype
        x = x.float()
        base_mask = mask
        with torch.no_grad():
            with torch.amp.autocast(x.device.type, enabled=False):
                if mask is None:
                    x = self.spectrogram(x)+self.eps
                    x = x.log()
                else:
                    x, mask = self.spectrogram(x, mask)
                    x = torch.log(x + self.eps) * mask
                if self.training:
                    for _ in range(self.num_apply_spec_aug):
                        if getattr(self.specaug, "mask_aware", False):
                            x = self.specaug(x, mask)
                        else:
                            x = self.specaug(x)
                # `pool_freqs` pools the frequency axis only, so the frame mask
                # survives it unchanged.
                x = self.pool_freq(x.unsqueeze(1))
        x = x.to(xdtype)
        if base_mask is None:
            return x
        return x, mask.to(xdtype)
