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
Minimal Irreps (irreducible representations) implementation for SO(3).
Replaces e3nn.o3.Irreps for the subset used by DM2/NequIP.
"""

import math
import re
from typing import List
from typing import Tuple
from typing import Union

import numpy as np


class Irrep:
    """Single irreducible representation (l, p)."""

    def __init__(self, l_or_str, p=None):
        if isinstance(l_or_str, Irrep):
            self.l = l_or_str.l
            self.p = l_or_str.p
        elif isinstance(l_or_str, str):
            m = re.match(r"^(\d+)([eo])$", l_or_str.strip())
            if not m:
                raise ValueError(f"Cannot parse irrep string: '{l_or_str}'")
            self.l = int(m.group(1))
            self.p = 1 if m.group(2) == "e" else -1
        elif isinstance(l_or_str, tuple):
            self.l, self.p = int(l_or_str[0]), int(l_or_str[1])
        else:
            self.l = int(l_or_str)
            self.p = int(p)

    @property
    def dim(self):
        return 2 * self.l + 1

    def __mul__(self, other):
        """Tensor product selection rules: |l1-l2| <= l <= l1+l2, p = p1*p2."""
        other = Irrep(other) if not isinstance(other, Irrep) else other
        return [Irrep(l, self.p * other.p) for l in range(abs(self.l - other.l), self.l + other.l + 1)]

    def __eq__(self, other):
        if isinstance(other, str):
            other = Irrep(other)
        if not isinstance(other, Irrep):
            return False
        return self.l == other.l and self.p == other.p

    def __hash__(self):
        return hash((self.l, self.p))

    def __repr__(self):
        return f"{self.l}{'e' if self.p == 1 else 'o'}"


class Irreps:
    """Collection of irreducible representations with multiplicities."""

    def __init__(self, irreps_input: Union[str, list, "Irreps"]):
        if isinstance(irreps_input, Irreps):
            self.data = list(irreps_input.data)
        elif isinstance(irreps_input, list):
            self.data = []
            for item in irreps_input:
                if isinstance(item, tuple) and len(item) == 2:
                    mul, ir = item
                    self.data.append((int(mul), Irrep(ir)))
                else:
                    raise ValueError(f"Cannot parse list item: {item}")
        elif isinstance(irreps_input, str):
            self.data = self._parse(irreps_input)
        else:
            raise TypeError(f"Cannot create Irreps from {type(irreps_input)}")

    @staticmethod
    def _parse(s: str) -> List[Tuple[int, Irrep]]:
        result = []
        s = s.strip()
        if not s:
            return result
        for part in s.split("+"):
            part = part.strip()
            m = re.match(r"^(\d+)x(\d+[eo])$", part)
            if m:
                result.append((int(m.group(1)), Irrep(m.group(2))))
            else:
                m2 = re.match(r"^(\d+[eo])$", part)
                if m2:
                    result.append((1, Irrep(m2.group(1))))
                else:
                    raise ValueError(f"Cannot parse irreps part: '{part}'")
        return result

    @property
    def dim(self):
        return sum(mul * ir.dim for mul, ir in self.data)

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def __contains__(self, ir):
        ir = Irrep(ir) if not isinstance(ir, Irrep) else ir
        return any(ir == ir2 for _, ir2 in self.data)

    def __repr__(self):
        return " + ".join(f"{mul}x{ir}" for mul, ir in self.data)

    def simplify(self):
        """Merge consecutive irreps with same (l, p)."""
        if not self.data:
            return Irreps([])
        merged = []
        for mul, ir in self.data:
            if merged and merged[-1][1] == ir:
                merged[-1] = (merged[-1][0] + mul, ir)
            else:
                merged.append((mul, ir))
        return Irreps(merged)

    def sort(self):
        """Sort by (l, p). Returns (sorted_irreps, permutation, inverse_perm)."""
        indexed = list(enumerate(self.data))
        indexed.sort(key=lambda x: (x[1][1].l, x[1][1].p))
        perm = [x[0] for x in indexed]
        inv_perm = [0] * len(perm)
        for i, p in enumerate(perm):
            inv_perm[p] = i
        return Irreps([x[1] for x in indexed]), perm, inv_perm

    def slices(self):
        """Return list of (start, end) slices for each (mul, ir) block."""
        result = []
        offset = 0
        for mul, ir in self.data:
            size = mul * ir.dim
            result.append((offset, offset + size))
            offset += size
        return result


def _factorial(n):
    return math.factorial(n)


def wigner_3j(l1, l2, l3, m1, m2, m3):
    """Compute Wigner 3j symbol using the Racah formula."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return 0.0
    if abs(m1) > l1 or abs(m2) > l2 or abs(m3) > l3:
        return 0.0

    t_min = max(0, l2 - l3 - m1, l1 - l3 + m2)
    t_max = min(l1 + l2 - l3, l1 - m1, l2 + m2)

    if t_min > t_max:
        return 0.0

    prefactor = ((-1) ** (l1 - l2 - m3)
                 * math.sqrt(
                     _factorial(l1 + m1) * _factorial(l1 - m1)
                     * _factorial(l2 + m2) * _factorial(l2 - m2)
                     * _factorial(l3 + m3) * _factorial(l3 - m3))
                 * math.sqrt(
                     _factorial(l1 + l2 - l3)
                     * _factorial(l1 - l2 + l3)
                     * _factorial(-l1 + l2 + l3)
                     / _factorial(l1 + l2 + l3 + 1)))

    s = 0.0
    for t in range(t_min, t_max + 1):
        s += ((-1) ** t
              / (_factorial(t)
                 * _factorial(l1 + l2 - l3 - t)
                 * _factorial(l1 - m1 - t)
                 * _factorial(l2 + m2 - t)
                 * _factorial(l3 - l2 + m1 + t)
                 * _factorial(l3 - l1 - m2 + t)))

    return prefactor * s


def clebsch_gordan(l1, l2, l3):
    """Compute CG coefficient matrix of shape (2*l1+1, 2*l2+1, 2*l3+1).

    C[m1+l1, m2+l2, m3+l3] = <l1,m1,l2,m2|l3,m3>
    """
    d1, d2, d3 = 2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1
    cg = np.zeros((d1, d2, d3), dtype=np.float64)
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = m1 + m2
            if abs(m3) > l3:
                continue
            # CG = (-1)^(-l1+l2-m3) * sqrt(2*l3+1) * wigner_3j
            w3j = wigner_3j(l1, l2, l3, m1, m2, -m3)
            cg[m1 + l1, m2 + l2, m3 + l3] = (
                (-1) ** (-l1 + l2 - m3) * math.sqrt(2 * l3 + 1) * w3j
            )
    return cg


def tp_path_exists(irreps_in1, irreps_in2, ir_out):
    """Check if a tensor product path exists from irreps_in1 x irreps_in2 -> ir_out."""
    irreps_in1 = Irreps(irreps_in1).simplify()
    irreps_in2 = Irreps(irreps_in2).simplify()
    ir_out = Irrep(ir_out)
    for _, ir1 in irreps_in1:
        for _, ir2 in irreps_in2:
            if ir_out in ir1 * ir2:
                return True
    return False
