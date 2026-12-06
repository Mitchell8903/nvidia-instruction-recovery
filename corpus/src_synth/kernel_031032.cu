// task: Calculate instantaneous frequency on 3D volume, single precision
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculate_frequency(float* data, int idx) {
    const float h = 1.0f; // grid spacing
    const float dt = 1.0f / (32 * 1e9); // time step

    long long i = idx;
    long long j = i / (32 * 32);
    long long k = j / 32;

    if (i >= 32 * 32 * 32) return 0.0f; // bounds check

    float v_i = data[i];
    float v_j = (j < 32 - 1) ? data[i + 32] : v_i;
    float v_k = (k < 32 - 1) ? data[i + 32 * 32] : v_i;

    float freq = (v_i - v_k) / (h * dt);
    return freq;
}

extern "C" __global__ void kernel_entry(float* data, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32 * 32 * 32) return; // bounds check

    float freq = calculate_frequency(data, idx);
    output[idx] = freq;
}
