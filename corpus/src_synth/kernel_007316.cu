// task: Perform a backward Euler update for a diffusion term (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ u_new, float* __restrict__ u_old, float dt, int nx) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;

    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        u_new[idx] = u_old[idx] - dt * (u_old[(idx > 0 ? idx - 1 : 0)] - 2.0f * u_old[idx] + u_old[(idx < nx - 1 ? idx + 1 : nx - 1)]);
    }
    __syncthreads(); // This barrier will cause divergence
}
