// task: 3D Explicit Leapfrog method for Wave equation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u: output array of size nx*ny*nz
//         d_u_prev: input array of size nx*ny*nz, previous time step
//         d_u_next: input array of size nx*ny*nz, next time step
//         nx, ny, nz: dimensions of the grid
//         dt: time step size
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx+32-1)/32, (ny+32-1)/32, (nz+32-1)/32
extern "C" __global__ void kernel_entry(float* d_u, float* d_u_prev, float* d_u_next, int nx, int ny, int nz, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    const int idx = i + j * nx + k * nx * ny;
    float laplacian = 0.0f;

    // Central point
    laplacian += d_u_prev[idx];

    // X direction
    if (i > 0 && i < nx - 1) {
        laplacian -= d_u_prev[idx - 1];
        laplacian -= d_u_prev[idx + 1];
        laplacian += 2.0f * d_u_prev[idx];
    } else if (i == 0) {
        laplacian -= d_u_prev[idx + 1];
        laplacian += 2.0f * d_u_prev[idx];
    } else {
        laplacian -= d_u_prev[idx - 1];
        laplacian += 2.0f * d_u_prev[idx];
    }

    // Y direction
    if (j > 0 && j < ny - 1) {
        laplacian -= d_u_prev[idx - nx];
        laplacian -= d_u_prev[idx + nx];
        laplacian += 2.0f * d_u_prev[idx];
    } else if (j == 0) {
        laplacian -= d_u_prev[idx + nx];
        laplacian += 2.0f * d_u_prev[idx];
    } else {
        laplacian -= d_u_prev[idx - nx];
        laplacian += 2.0f * d_u_prev[idx];
    }

    // Z direction
    if (k > 0 && k < nz - 1) {
        laplacian -= d_u_prev[idx - nx * ny];
        laplacian -= d_u_prev[idx + nx * ny];
        laplacian += 2.0f * d_u_prev[idx];
    } else if (k == 0) {
        laplacian -= d_u_prev[idx + nx * ny];
        laplacian += 2.0f * d_u_prev[idx];
    } else {
        laplacian -= d_u_prev[idx - nx * ny];
        laplacian += 2.0f * d_u_prev[idx];
    }

    // Update the output array
    d_u_next[idx] = 2.0f * d_u_prev[idx] - d_u[idx] + dt * dt * laplacian;
}
