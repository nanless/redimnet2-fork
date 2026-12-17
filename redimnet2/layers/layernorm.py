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
import functools
import numpy as np
import torch.nn as nn
from typing import List
from torch import Tensor
import torch.nn.functional as F
from collections import OrderedDict
from typing import Iterable, Optional

class LayerNorm(nn.Module): # ⚡
    """ LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, T, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, T).
    """
    def __init__(self, C, eps=1e-6, data_format="channels_last", native_layernorm: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(C))
        self.bias = nn.Parameter(torch.zeros(C))
        self.eps = eps
        self.data_format = data_format
        self.native_layernorm = bool(native_layernorm)
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.C = (C, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.C, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            if getattr(self, "native_layernorm", False):
                if x.ndim == 3:
                    return F.layer_norm(
                        x.transpose(1, 2), self.C, self.weight, self.bias, self.eps
                    ).transpose(1, 2)
                elif x.ndim == 4:
                    return F.layer_norm(
                        x.permute(0, 2, 3, 1), self.C, self.weight, self.bias, self.eps
                    ).permute(0, 3, 1, 2)
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            
            w = self.weight
            b = self.bias
            for _ in range(x.ndim-2):
                w = w.unsqueeze(-1)
                b = b.unsqueeze(-1)
            x = w * x + b # ⚡
            return x
        
    def extra_repr(self) -> str:
        return ", ".join([f"{k}={v}" for k,v in {"C" : self.C, "data_format" : self.data_format, "eps" : self.eps}.items()])


class MaskedLayerNorm(LayerNorm):
    """Mask-aware ``LayerNorm`` matching parent channel-only reduction and re-zeroing padded positions.

    This is a plain ``LayerNorm`` subclass, so parameter names and checkpoint keys are unchanged.
    """

    mask_aware = True

    def forward(self, x, mask=None):
        if mask is None:
            return super().forward(x)
        from redimnet2.layers.masking import as_mask_like
        if self.data_format == "channels_last":
            out = super().forward(x)
            if x.ndim >= 3:
                m = mask.reshape(mask.size(0), *([1] * (x.ndim - 3)), mask.size(-1), 1).to(out.dtype)
                out = out * m
            return out, mask
        # channels_first: x is (B, C, ..., T); reduce ONLY over dim=1 in FP32 matching parent LayerNorm.
        orig_dtype = x.dtype
        m = as_mask_like(x, mask).to(orig_dtype)
        x32 = x.float()
        u = x32.mean(1, keepdim=True)
        s = (x32 - u).pow(2).mean(1, keepdim=True)
        xn = (x32 - u) / torch.sqrt(s + self.eps)
        w = self.weight.float()
        b = self.bias.float()
        for _ in range(x32.ndim - 2):
            w = w.unsqueeze(-1)
            b = b.unsqueeze(-1)
        out = (w * xn + b).to(orig_dtype)
        return out * m, mask


def set_native_layernorm_(module: nn.Module, enabled: bool = True) -> int:
    """Toggle ONNX opset-17 native F.layer_norm on all LayerNorm modules."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, LayerNorm):
            mod.native_layernorm = bool(enabled)
            count += 1
    return count
