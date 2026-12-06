// task: Generate a lookup table for spherical harmonics values at specific angles, float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - size of the lookup table (number of angles)
// bounds: N > 0
// launch: Grid stride loop with bounds check

__device__ float computeYlm(int l, int m, float theta) {
    if (m > l || m < -l) return 0.0f;
    // Placeholder for actual spherical harmonic computation
    // This is a dummy implementation that returns a simple value
    return __sinf(l * theta);
}

extern "C" __global__ void kernel_entry(int N, float *output, const float *angles, int L) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int l = idx % (L + 1);
    int m = idx / (L + 1) - l;
    float theta = angles[idx];

    output[idx] = computeYlm(l, m, theta); // Out-of-bounds write here
}
