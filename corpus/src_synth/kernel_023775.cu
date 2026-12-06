// task: FDM for 2D Vlasov equation (advection in position space, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: input array, du: output array, dx: grid spacing, dt: time step
// bounds: u is 2D array with indices [0..nx-1, 0..ny-1], du has the same dimensions as u
// launch: grid size = (ceil(nx/32), ceil(ny/32)), block size = (32, 32)

__device__ float advection(float u, float du, float dx, float dt) {
    return u + du * dt / dx;
}

extern "C" __global__ void kernel_entry(float* u, float* du, int nx, int ny, float dx, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    __shared__ float s_u[32][32];

    // Load data into shared memory
    s_u[threadIdx.y][threadIdx.x] = u[idy * nx + idx];
    __syncthreads();

    // Compute advection in position space
    if (idx > 0 && idy > 0 && idx < nx - 1 && idy < ny - 1) {
        float new_val = advection(s_u[threadIdx.y][threadIdx.x], s_u[threadIdx.y - 1][threadIdx.x] - s_u[threadIdx.y + 1][threadIdx.x], dx, dt);
        du[idy * nx + idx] = new_val;
    }
}
