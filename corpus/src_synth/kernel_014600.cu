// task: Generate uniform float numbers (Xorshift32) into a pre-allocated texture memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed value for Xorshift32, out: pointer to output texture memory
// bounds: grid and block sizes must be equal; no upper bound on grid size
// launch: 1D launch with gridDim.x == blockDim.x
extern "C" __global__ void kernel_entry(unsigned int seed, float* out) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int x = seed;

    // Xorshift32 algorithm
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    out[idx + 1] = __int_as_float(x) / 4294967296.0f; // Convert to float and normalize, oob read
}
