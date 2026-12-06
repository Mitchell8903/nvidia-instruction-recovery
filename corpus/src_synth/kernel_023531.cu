// task: 2D ADI solver Y-sweep (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_old: input array of size [nx][ny], read-only
//        u_new: output array of size [nx][ny], write-only
//        alpha: float, diffusion coefficient
//        dx2: float, squared grid spacing in x direction
//        dt:  float, time step
// bounds: nx > 0, ny > 0, 1 <= tx < nx, 0 <= ty < ny
// launch: (nx + tx - 1) / tx, ty

__device__ void adi_y_sweep_step(float* u_old, float* u_new, int nx, int ny, float alpha, float dx2, float dt, int x_idx) {
    __shared__ float s_u[16][16];

    int y = threadIdx.y;
    int ty = blockIdx.y * blockDim.y;

    if (y < ny && x_idx + threadIdx.x < nx) {
        s_u[y][threadIdx.x] = u_old[(ty + y) * nx + x_idx];
    }
    __syncthreads();

    if (y > 0 && y < ny - 1 && x_idx + threadIdx.x < nx) {
        float laplacian_y = (s_u[y - 1][threadIdx.x] + s_u[y + 1][threadIdx.x] - 2 * s_u[y][threadIdx.x]) / dx2;
        u_new[(ty + y) * nx + x_idx] = s_u[y][threadIdx.x] + alpha * laplacian_y * dt;
    }
}

extern "C" __global__ void kernel_entry(float* u_old, float* u_new, int nx, int ny, float alpha, float dx2, float dt) {
    if (blockIdx.x * blockDim.x + threadIdx.x < nx) {
        adi_y_sweep_step(u_old, u_new, nx, ny, alpha, dx2, dt, blockIdx.x * blockDim.x + threadIdx.x);
    }
}
