// task: FDM explicit scheme for a 1D grid, where the interest rate is a function of time (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float get_rate(float* drdt, int t) {
    if (t < 0 || t >= blockDim.y) return 0.0f; // bounds check
    return drdt[t];
}

extern "C" __global__ void kernel_entry(float* u, int n, float dt, float* drdt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float rate = get_rate(drdt, blockIdx.y);
    float next_u = u[idx] + dt * rate; // update using explicit scheme

    // Remove the __syncthreads() to introduce race
    // __syncthreads(); // Ensure all reads/writes complete

    u[idx] = next_u; // write back the updated value
}
