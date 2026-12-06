// task: Float 1D Wiener-Hopf equation solver (for optimal FIR filter)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float wiener_hpf(float h, float r) {
    return h / (h * h + r * r);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* response,
    float* output,
    int n_samples
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float h = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        if (i == idx) continue;
        h += input[i] * response[i];
    }

    float r = input[idx] * input[idx];
    output[idx] = wiener_hpf(h, r);
}
