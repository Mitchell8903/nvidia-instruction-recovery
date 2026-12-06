// task: Compute new particle velocities (double) for a specific population-based PSO variant.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pVel: double* [output] - New particle velocities
// bounds: N >= 1, D >= 1
// launch: gridDim.x * blockDim.x >= N

__device__ void updateVelocity(double& v, const double& pBest, const double& gBest, const double& x, const double& c1, const double& c2, const double& r1, const double& r2) {
    v = (c1 * r1 * (pBest - x)) + (c2 * r2 * (gBest - x));
}

extern "C" __global__ void kernel_entry(double* pVel, const double* pBest, const double* gBest, const double* pCurr, const double* c1, const double* c2, const double* r1, const double* r2, int N, int D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    for (int d = 0; d < D; ++d) {
        updateVelocity(pVel[idx * D + d], pBest[idx * D + d], gBest[d], pCurr[idx * D + d], c1[d], c2[d], r1[idx * D + d], r2[idx * D + d]);
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
