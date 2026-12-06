// task: Initialize particle positions (float) with Sobol quasi-random sequences.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Sobol sequence parameters for 1D
    const unsigned int s0 = 2862933555773362104ULL; // multiplier
    const unsigned int s1 = 1442695040888963407ULL; // offset

    // Sobol sequence for dimension 0 (x-axis)
    unsigned long long a = idx;
    unsigned long long g = 1;
    float sobol = 0.0f;

    while (a > 0) {
        if (a & 1)
            sobol += (g / 2.0f);
        g *= s0;
        g &= 0xFFFFFFFFFFFFFFFFULL;
        a >>= 1;
    }

    pos[idx] = sobol * 2.0f - 1.0f; // Normalize to [-1, 1]
}
