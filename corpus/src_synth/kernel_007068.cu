// task: Perform pairwise force calculation with L2 cache hints (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: position array, n: number of particles
// bounds: n > 0
// launch: grid-stride loop, one block per particle

__device__ double l2_norm(const double& a) {
    return sqrt(a * a);
}

extern "C" __global__ void kernel_entry(double* x, int n) {
    const int idx = blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    double force = 0.0;
    for (long long j = 0; j <= n; ++j) { // Out-of-bounds write here
        if (j == idx) continue;
        double dx = x[idx * 2] - x[j * 2];
        double dy = x[idx * 2 + 1] - x[j * 2 + 1];
        double r = l2_norm(dx * dx + dy * dy);
        force += (dx / r + dy / r) * r;
    }

    // Store the result in a shared memory or global memory if needed
}
