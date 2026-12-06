// task: Compute `float` SPH artificial conduction for thermal diffusion.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* s : output buffer for SPH artificial conduction
// bounds: n >= 1, h > 0, m > 0
// launch: threads >= n, blocks = 1

__device__ inline float kernel_sp(float r, float h) {
    if (r <= h) return (h - r) / (h * h);
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* s, const float* x, const float* v, const float* m, int n, float h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;
        float dx = x[idx] - x[j];
        float r2 = dx * dx;
        float r = sqrtf(r2);
        if (r > h) continue;

        float kernel_value = kernel_sp(r, h);
        sum += m[j] * kernel_value * v[j];
    }

    s[idx + 1] = sum / m[idx]; // oob_write vulnerability
}
