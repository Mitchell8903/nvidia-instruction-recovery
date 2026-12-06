// task: Generate pseudo-random `float` sequence using a key for spread spectrum watermarking.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed - initial seed value
// bounds: seed >= 0
// launch: gridDim.x * blockDim.x must be at least the length of the sequence to generate
extern "C" __global__ void kernel_entry(unsigned int* seed, float* output, size_t length) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    unsigned int local_seed = seed[0];
    for (size_t i = 0; i < idx; ++i) {
        local_seed = (local_seed * 1664525u + 1013904223u) & 0xFFFFFFFFu;
    }
    output[idx] = static_cast<float>(local_seed) / 4294967296.0f;
}
