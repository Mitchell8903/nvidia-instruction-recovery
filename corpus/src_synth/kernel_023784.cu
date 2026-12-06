// task: 2D FDM for heat equation with heat source computed on-the-fly (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_u: output temperature field, dx: grid spacing, dt: time step, alpha: thermal diffusivity, N: grid size
// bounds: 1 <= N <= max_grid_size
// launch: gridDim.x * blockDim.x >= N and gridDim.y * blockDim.y >= N

__device__ double compute_heat_source(double x, double y) {
    return sin(x) * cos(y);
}

extern "C" __global__ void kernel_entry(double* d_u, double dx, double dt, double alpha, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N) return;

    double u_old = d_u[idx + idy * N];
    double h_s = compute_heat_source(idx * dx, idy * dx);

    double laplacian = 0.0;
    if (idx > 0) laplacian += d_u[(idx - 1) + idy * N] - u_old;
    if (idx < N - 1) laplacian += d_u[(idx + 1) + idy * N] - u_old;
    if (idy > 0) laplacian += d_u[idx + (idy - 1) * N] - u_old;
    if (idy < N - 1) laplacian += d_u[idx + (idy + 1) * N] - u_old;

    double u_new = u_old + alpha * dt / dx * dx * laplacian + h_s * dt;

    d_u[idx + idy * N] = u_new;
}
