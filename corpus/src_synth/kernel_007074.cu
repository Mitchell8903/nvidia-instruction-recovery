// task: Compute forces with a switching function for smooth potential cutoff (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: positions of particles (float*, 2*N)
//         f: force to be computed (float*, N)
//         r0: distance at which switching function starts to affect forces (double)
// bounds: N > 0, x and f are aligned and accessible
// launch: grid stride loop, block size must be power of 2

__device__ double switching_function(double r, double r0) {
    if (r < r0) return 1.0;
    else return 0.5 * (cos((M_PI / 2) * ((r - r0) / r0)) + 1);
}

extern "C" __global__ void kernel_entry(float* x, float* f, double r0) {
    const int N = blockDim.x << (gridDim.x - blockIdx.x);
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    double force = 0.0;

    for (int j = 0; j < N; ++j) {
        if (i == j) continue;
        double dx = x[2 * i] - x[2 * j];
        double dy = x[2 * i + 1] - x[2 * j + 1];
        double r2 = dx * dx + dy * dy;

        if (r2 > 0.0) {
            double r = sqrt(r2);
            double d_r = switching_function(r, r0);
            force += d_r * (dx / r + dy / r);
        }
    }

    f[tid] = static_cast<float>(force);
}
