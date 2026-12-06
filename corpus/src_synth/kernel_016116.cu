// task: Compute 3D pressure vertical velocity (omega) using the continuity equation (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   p_in: input pressure field, q_in: input velocity field, omega_out: output vertical velocity field
// bounds: grid is a cube with dimensions (nx, ny, nz), indices range from 0 to nx-1, ny-1, nz-1
// launch: 1 block per thread, linearized index for global memory access

extern "C" __global__ void kernel_entry(double* p_in, double* q_in, double* omega_out, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
        const double p_i = p_in[i * nx * ny + j * nx + k];
        const double q_j = q_in[(i * nx + j) * nz + k];

        omega_out[i * nx * ny + j * nx + k] = (p_i - p_in[(i * nx + j) * nz + k]) / ((double)(nz - 1)) + q_j;
    }
}
