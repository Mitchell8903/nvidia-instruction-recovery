// task: Generate random orthogonal matrix (Haar measure approx, floats).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    float value = 0.0f;
    // Generate a random number and normalize to unit sphere
    for (int i = 0; i < n; ++i) {
        value += out[idx * n + i] * out[idx * n + i];
    }
    value = sqrtf(value);
    if (value > 1.0e-5f) {
        for (int i = 0; i < n; ++i) {
            out[idx * n + i] /= value;
        }
    } else {
        // Fallback in case of numerical instability
        out[idx * n + idx % n] = 1.0f;
        if ((idx / n) % 2 == 1) {
            out[idx * n + idx % n] = -1.0f;
        }
    }
}
