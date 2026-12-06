// task: 3D SOR iteration for Laplace equation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void sor_step(const double* in, double* out, int nx, int ny, int nz, int i, int j, int k) {
    int idx = k * nx * ny + j * nx + i;
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1) {
        out[idx] = 0.25 * (in[idx - 1] + in[idx + 1] + in[idx - nx] + in[idx + nx] + in[idx - nx * ny] + in[idx + nx * ny] - 6 * in[idx]);
    } else {
        out[idx] = in[idx];
    }
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        sor_step(input, output, nx, ny, nz, i, j, k);
        __syncthreads(); // Remove this barrier
    }
}
