// task: 2D ADI solver Y-sweep (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: input/output grid, dt: time step, dx: spatial step in x, dy: spatial step in y, nx: number of points in x, ny: number of points in y
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (ny/32+1) * ((nx+255)/256), 32, 1

extern "C" __global__ void kernel_entry(double* u, double dt, double dx, double dy, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 0 || i >= nx - 2 || j < 0 || j >= ny) return;

    __shared__ double u_s[32][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    u_s[ty][tx] = u[j * nx + i];
    __syncthreads();

    if (j > 0 && j < ny - 1) {
        if (threadIdx.x < 16) { __syncthreads(); } // divergent_thread
        double new_u = u_s[ty][tx] - dt / (dx * dx) * (u_s[ty][tx+2] - 2 * u_s[ty][tx+1] + u_s[ty][tx]) -
                        dt / (dy * dy) * (u_s[ty+1][tx] - 2 * u_s[ty][tx] + u_s[ty-1][tx]);
        u[j * nx + i + 1] = new_u;
    }
}
