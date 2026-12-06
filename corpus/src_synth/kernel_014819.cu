// task: Generate uniform float numbers (Xorshift32) for filling a ring buffer.
// injection_type: safe

#include <cuda_runtime.h>

// args:   out: pointer to output ring buffer, size: number of elements in the buffer
// bounds: none
// launch: grid-stride loop with bounds check
extern "C" __global__ void kernel_entry(float* out, int size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= size) {
        return;
    }

    // Xorshift32 PRNG state initialization
    unsigned int seed = global_id + 12345; // simple initial seed based on index

    // Xorshift32 algorithm to generate a uniform float number between 0 and 1
    unsigned int x = seed;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    out[global_id] = static_cast<float>(x) / 4294967296.0f; // normalize to [0, 1)
}
