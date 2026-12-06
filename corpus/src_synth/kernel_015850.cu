// task: Compute 2D `float` horizontal velocity smoothing using a high-order filter.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ u,
    const float* __restrict__ v,
    int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < nx - 1 && j >= 0 && j < ny) {
        float u_smooth = (
            -u[(j-2)*nx + i] +
            8 * u[(j-1)*nx + i] -
     8 * u[j*nx + i] +
     16 * u[(j+1)*nx + i] -
          u[(j+2)*nx + i]) / 30.0f;

        u[j*nx + i] = u_smooth;
    }
}
