// task: Compute new particle velocities (double) using local best (lBest) information.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: double* - particle positions, n: int - number of particles, lBest: const double* - local best positions, omega: double - inertia weight
// bounds: 0 <= i < n, lBest[i] is valid for all i
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* x, int n, const double* lBest, double omega) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double s_lBest[1];
    if (threadIdx.x == 0) s_lBest[0] = lBest[idx];
    __syncthreads();

    double newV = omega * x[idx] + (s_lBest[0] - x[idx]);
    x[idx] = newV;
}
