# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SBUF-in / SBUF-out per-token sum-of-squares helper.

Used by attention_ltx2, which holds Q resident in SBUF as qT_all and calls this directly.
Kept in its own module with no cross-file deps so it can be imported without pulling in the
full attention_ltx2 transitive imports.
"""

import nki.isa as nisa
import nki.language as nl


def sqsum_sbuf_chunk_gpsimd(sq_scratch, sumsq_sbuf, q_sbuf, clen, q_c0=0):
    """GpSimd variant: same per-token L2**2, with the partition-axis sum done by
    tensor_partition_reduce instead of nc_matmul, so it costs no Tensor time and no PSUM bank.

    The nc_matmul form contracts the partition axis to produce ONE output partition, i.e. it
    occupies the whole 128x128 PE array to fill 1/128 of it, and needs an ones_d1 LDWEIGHTS per
    call, so its MAC rate is far below that of the kernel's other matmuls. Where Tensor is the
    binding engine and GpSimd has slack, routing the reduce here is strictly cheaper; where
    Tensor has slack it is not, which is why the PE form remains default.

    q_sbuf: (d, clen) SBUF, d on the partition axis. Output -> sumsq_sbuf[:1, :clen] SBUF fp32.
    tensor_partition_reduce writes the result to partition 0 only; consumers must read row 0
    (or broadcast) rather than assuming all partitions hold it.
    """
    nisa.tensor_tensor(dst=sq_scratch[:, :clen], data1=q_sbuf[:, q_c0:q_c0+clen],
                       data2=q_sbuf[:, q_c0:q_c0+clen], op=nl.multiply)
    nisa.tensor_partition_reduce(sumsq_sbuf[:, :clen], nl.add, sq_scratch[:, :clen])


def sqsum_sbuf_chunk(sq_scratch, sumsq_psum, evict_sbuf, q_sbuf, d, clen, ones_d1,
                     reduce_engine="pe", q_c0=0):
    """Per-token L2² for one chunk, SBUF-in / SBUF-out.

    q_sbuf: (d, clen) SBUF with d on the partition axis.
    Output -> evict_sbuf[:1, :clen] SBUF.
    Three ops on the default (reduce_engine="pe") path:
      1. tensor_tensor(square) : q² [Vector, bf16 for the PE-native operand]
      2. nc_matmul(ones_d1 @ q²) : sum over d via partition-axis contraction [Tensor, fp32 PSUM]
      3. tensor_copy(evict)    : PSUM -> SBUF [Scalar/Vector, engine chosen by caller alloc]

    reduce_engine="gpsimd" replaces steps 2-3 with a single tensor_partition_reduce straight to
    evict_sbuf: no Tensor time, no PSUM bank, one fewer op. See sqsum_sbuf_chunk_gpsimd for why
    the PE form is expensive and why it nonetheless stays the default.

    ones_d1 must be (d, 1) bf16 with all ones. sumsq_psum is (1, chunk) fp32 in nl.psum
    (unused when reduce_engine="gpsimd"). sq_scratch is (d, chunk) bf16 SBUF for the squared
    operand.
    """
    # q_c0 lets the caller pass ONE contiguous (d, Sq) per-head buffer and read the tile at
    # column q_c0, instead of a per-tile buffer. That is what lets the flash slice a wide moving
    # operand directly and skip the staging gather.
    if reduce_engine == "gpsimd":
        sqsum_sbuf_chunk_gpsimd(sq_scratch, evict_sbuf, q_sbuf, clen, q_c0=q_c0)
        return
    nisa.tensor_tensor(dst=sq_scratch[:, :clen], data1=q_sbuf[:, q_c0:q_c0+clen],
                       data2=q_sbuf[:, q_c0:q_c0+clen], op=nl.multiply)
    nisa.nc_matmul(dst=sumsq_psum[:, :clen], stationary=ones_d1, moving=sq_scratch[:, :clen], accumulate=False)
    nisa.tensor_copy(dst=evict_sbuf[:, :clen], src=sumsq_psum[:, :clen])
