// task: Apply periodic boundary conditions with ghost cell updates for 2D advection (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* u_new, float* v_new, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 0 || i >= nx || j < 0 || j >= ny) return;

    __shared__ float u_sh[2][3], v_sh[2][3];

    u_sh[threadIdx.y % 2][threadIdx.x] = u[(j - 1 + ny) % ny * nx + (i - 1 + nx) % nx];
    u_sh[threadIdx.y % 2][(threadIdx.x + 1) % 3] = u[(j - 1 + ny) % ny * nx + i];
    v_sh[threadIdx.y % 2][threadIdx.x] = v[(j - 1 + ny) % ny * nx + (i - 1 + nx) % nx];
    v_sh[threadIdx.y % 2][(threadIdx.x + 1) % 3] = v[(j - 1 + ny) % ny * nx + i];

    // Removed __syncthreads() here

    int im1 = (i - 1 + nx) % nx;
    int ip1 = (i + 1) % nx;
    int jm1 = (j - 1 + ny) % ny;
    int jp1 = (j + 1) % ny;

    // Swap the order of read and write
    u_new[j * nx + i] = u_sh[(threadIdx.y + 1) % 2][0];
    v_new[j * nx + i] = v_sh[(threadIdx.y + 1) % 2][0];

    __syncthreads();
}
