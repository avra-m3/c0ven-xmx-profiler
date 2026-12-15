// Each hardware thread runs eight independent DPAS chains on unit matrices.
#include "builtins.h"

#define PROBE(name, op, a, b)                                                     \
  REQD_SG __kernel void name(__global const uint *input, __global float8 *out, uint rounds) { \
    uint x = input[get_global_id(0)];                                              \
    float8 acc[8];                                                                \
    for (uint i = 0; i < 8; ++i) acc[i] = (float8)((float)i);                     \
    for (uint r = 0; r < rounds; ++r)                                             \
      __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 8; ++i)            \
        acc[i] = op(a, b, acc[i]);                                                \
    for (uint i = 0; i < 8; ++i) out[get_global_id(0)*8+i] = acc[i];              \
  }

PROBE(rate_f16, dpas_f16, as_short8((uint4)(x)), as_int8((uint8)(x)))
PROBE(rate_bf16, dpas_bf16, as_short8((uint4)(x)), as_int8((uint8)(x)))
PROBE(rate_tf32, xmx_dpas_tf32, (float4)(as_float(x)), (float8)(as_float(x)))

REQD_SG __kernel void stream_copy(__global const uint4 *src, __global uint4 *dst) {
  dst[get_global_id(0)] = src[get_global_id(0)];
}
