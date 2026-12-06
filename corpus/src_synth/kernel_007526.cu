// task: Calculate `a_div` term for DFSPH velocity divergence correction (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_a_div(float *u, float *v, float *w, int i, int j, int k, int nx, int ny, int nz) {
    float a_div = 0.0f;

    // Bounds checks for i, j, k
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1) {
        float du_x = u[(i + 1) * ny * nz + j * nz + k] - u[(i - 1) * ny * nz + j * nz + k];
        float dv_y = v[i * ny * nz + (j + 1) * nz + k] - v[i * ny * nz + (j - 1) * nz + k];
        float dw_z = w[i * ny * nz + j * nz + (k + 1)] - w[i * ny * nz + j * nz + (k - 1)];
        a_div = du_x + dv_y + dw_z;
    }

    return a_div;
}

extern "C" __global__ void kernel_entry(float *u, float *v, float *w, float *a_div_field, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds checks for grid indices
    if (i < nx && j < ny && k < nz) {
        a_div_field[i * ny * nz + j * nz + k] = calculate_a_div(u, v, w, i, j, k, nx, ny, nz);
    }
}
