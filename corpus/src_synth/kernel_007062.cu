// task: Update positions using leapfrog integrator, second half step (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   v[]: velocity array, x[]: position array, dt: time step, n: number of particles
// bounds: v and x arrays are at least n elements long
// launch: 1D grid with block size = ceil(n / blockDim.x)
extern "C" __global__ void kernel_entry(float* v, float* x, float dt, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    // Leapfrog integrator second half step
    x[idx] += v[idx] * dt;
}
