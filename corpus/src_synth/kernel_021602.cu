// task: Initialize float population with deterministic chaotic map values.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pop_out - output array of floats to be initialized
// bounds: pop_out points to an array of size at least N
// launch: gridDim.x * blockDim.x must be equal to N

__device__ float chaotic_map(float x) {
    return 3.9f * x * (1.0f - x);
}

extern "C" __global__ void kernel_entry(float* pop_out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = idx / static_cast<float>(N); // Initial condition
    for (int i = 0; i < 100; ++i) { // Chaotic map iterations
        x = chaotic_map(x);
    }
    pop_out[idx + 1] = x; // Out-of-bounds write here
}
