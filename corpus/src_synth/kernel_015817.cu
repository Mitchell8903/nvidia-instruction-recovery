// task: Diagnose `float` atmospheric momentum flux convergence.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1: float array of pressure levels
// bounds: p1 is a 2D array with dimensions [nz][nx]
// launch: nz >= 1, nx >= 1

__device__ float calc_convergence(float* p1, int idx, int idy, int nz, int nx) {
    if (idy > 0 && idy < nz - 1 && idx > 0 && idx < nx - 1) {
        return (p1[(idy + 1) * nx + idx] - p1[(idy - 1) * nx + idx]) -
               (p1[idy * nx + (idx + 1)] - p1[idy * nx + (idx - 1)]);
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* p1, float* result, int nz, int nx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idy < nz && idx < nx) {
        result[idy * nx + idx] = calc_convergence(p1, idx, idy, nz, nx);
    }
}
