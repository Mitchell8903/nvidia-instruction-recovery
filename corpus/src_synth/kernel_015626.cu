// task: Compute `float` vertical advection of momentum using upwind differencing and shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f(u): input momentum field, d_u: output momentum field, dx: grid spacing, dt: time step, ghost: number of ghost cells
// bounds: f, d_u must be 2D arrays with bounds [ghost:nx+ghost][ghost:ny+ghost], dx > 0, dt >= 0, ghost > 0
// launch: (nx + 2*ghost)/block.x * (ny + 2*ghost)/block.y, block.x * block.y < 512

__device__ float upwind(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* f_u, float* d_u, int nx, int ny, int ghost, float dx, float dt) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x - ghost;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y - ghost;

    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) return;

    __shared__ float s_u[16][16];
    s_u[threadIdx.y][threadIdx.x] = f_u[iy*nx + ix];
    __syncthreads();

    const float u_x = (ix > 0 && ix <= nx) ? (s_u[threadIdx.y][threadIdx.x + 1] - s_u[threadIdx.y][threadIdx.x - 1]) / (2 * dx) : 0.0f; // OOB READ: changed from < nx-1 to <= nx
    const float advection = dt * u_x;

    d_u[iy*nx + ix] = f_u[iy*nx + ix] - advection;
}
