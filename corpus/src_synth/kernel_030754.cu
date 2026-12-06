// task: Additive synthesis summing multiple sine oscillators (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   output (float*), count (int), freqs (const float*), phases (const float*), amplitudes (const float*), dt (float)
// bounds: output has at least gridDim.x * blockDim.x elements, freqs, phases, and amplitudes have count elements
// launch: 1D grid and block size

__device__ float sine(float x) {
    return sinf(x);
}

extern "C" __global__ void kernel_entry(float* output, int count, const float* freqs, const float* phases, const float* amplitudes, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += amplitudes[i] * sine(freqs[i] * idx * dt + phases[i]);
    }
    output[idx + 1] = sum; // Out-of-bounds write
}
