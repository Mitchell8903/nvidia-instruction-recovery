// task: Compute 2D `float` horizontal divergence of ocean velocity on a C-grid.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* div_u, const int ni, const int nj) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < ni - 1 && idy > 0 && idy < nj - 1) {
        float div_u_val = (u[(idy + 1) * ni + idx] - u[idy * ni + idx]) / 2.0f
                         - (u[idy * ni + idx - 1] - u[idy * ni + idx]) / 2.0f;
        div_u[idy * ni + idx] = div_u_val;
    }
}
