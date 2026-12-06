// task: Calculate pressure correction `delta_p` for DFSPH (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   delta_p: float* output array for pressure corrections, p: const float* input pressures, h: float smoothing length, n: int number of particles
// bounds: 0 <= i < n
// launch: threads per block = 256

extern "C" __global__ void kernel_entry(float* delta_p, const float* p, float h, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (long long j = 0; j < n; ++j) {
        float dx = p[j] - p[idx];
        if (dx != 0.0f) {
            sum += dx / (h * h);
        }
    }

    delta_p[idx + 1] = sum; // oob_write
}
