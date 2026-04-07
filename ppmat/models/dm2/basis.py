# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Bessel and Gaussian radial basis functions.
Ported from graphite.nn.basis.
"""

import math

import paddle


def bessel(x, start=0.0, end=1.0, num_basis=8, eps=1e-5):
    """Expand scalar features into radial Bessel basis function values."""
    x = x.unsqueeze(-1) - start + eps
    c = end - start
    n = paddle.arange(1, num_basis + 1, dtype=x.dtype)
    return ((2.0 / c) ** 0.5) * paddle.sin(n * math.pi * x / c) / x


def gaussian(x, start=0.0, end=1.0, num_basis=8):
    """Expand scalar features into Gaussian basis function values."""
    mu = paddle.linspace(start, end, num_basis).astype(x.dtype)
    step = mu[1] - mu[0]
    diff = (x.unsqueeze(-1) - mu) / step
    return paddle.exp(-diff.pow(2)) / 1.12
