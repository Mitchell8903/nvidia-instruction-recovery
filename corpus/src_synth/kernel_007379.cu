// task: Calculate pseudo-time step for steady-state solution using local CFL (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, const float* v, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float dt = u[idx] / v[idx];
    if (dt < 0.1f) {
        u[idx] = dt;
        __syncthreads();
    } else {
        u[idx] = 0.1f;
    }
}
