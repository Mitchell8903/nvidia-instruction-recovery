// task: Compute a numerical flux for Discontinuous Galerkin method using Roe solver (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float fmaxf(float a, float b) {
    return a > b ? a : b;
}

__device__ float fminf(float a, float b) {
    return a < b ? a : b;
}

__device__ void roe_flux(
    const float* u1, const float* u2,
    float* flux, int dim) {
    float u_avg = 0.5 * (u1[0] + u2[0]);
    float q1 = u1[0], q2 = u2[0];
    
    for (int d = 1; d <= dim; ++d) {
        flux[d - 1] = u_avg * (q2 - q1);
    }
}

extern "C" __global__ void kernel_entry(
    const float* u1, const float* u2,
    float* flux, int dim, int N) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        roe_flux(&u1[idx * dim], &u2[idx * dim], &flux[idx * dim], dim);
    }
}
