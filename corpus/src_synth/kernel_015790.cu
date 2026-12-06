// task: Calculate global `float` mean ocean kinetic energy.
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: float* - input array of x-component velocities
//         v: float* - input array of y-component velocities
//         n: int    - number of elements in the arrays
// bounds: n > 0, u and v point to valid memory for at least n elements
// launch: grid stride loop with block size 256

__device__ float calculateKineticEnergy(float ux, float uy) {
    return 0.5f * (ux * ux + uy * uy);
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float ke = calculateKineticEnergy(u[idx], v[idx]);
    atomicAdd(output, ke);
}
