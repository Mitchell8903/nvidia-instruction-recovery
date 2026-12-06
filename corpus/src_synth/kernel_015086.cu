// task: Calculate Lorentz boost of particle four-vectors (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1, p2 - input four-vectors (double), b - Lorentz boost factor (double)
// bounds: p1, p2, b are valid pointers to double arrays with at least 4 elements each
// launch: grid size of 1, block size of 1

__device__ void lorentz_boost(double* p, const double* p0, double b) {
    double gamma = 1.0 / sqrt(1.0 - b * b);
    for (int i = 0; i < 4; ++i) {
        p[i] = gamma * (p0[i] + b * p0[(i + 3) % 4]);
    }
}

extern "C" __global__ void kernel_entry(double* out, const double* p1, const double* p2, double b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return;

    lorentz_boost(&out[idx], &p1[idx], b);
    lorentz_boost(&out[idx + 5], &p2[idx], -b); // Shifted read index by +1
}
