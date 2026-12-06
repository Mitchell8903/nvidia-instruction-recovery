// task: FDTD 3D velocity field update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt - time step, dx, dy, dz - spatial steps in x, y, z directions
// bounds: grid size is at least 2x2x2 to avoid boundary issues
// launch: (dim3(gridSize), dim3(threadsPerBlock))
extern "C" __global__ void kernel_entry(float* u, float* v, float* w, int nx, int ny, int nz, float dt, float dx, float dy, float dz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= nx - 1 || idy >= ny - 1 || idz >= nz - 1) return;

    const float inv_dx2 = 1.0f / (dx * dx);
    const float inv_dy2 = 1.0f / (dy * dy);
    const float inv_dz2 = 1.0f / (dz * dz);

    __shared__ float s_u[3], s_v[3], s_w[3];

    // Load data into shared memory
    s_u[threadIdx.x + threadIdx.y * blockDim.x] = u[idx + idy * nx + idz * nx * ny];
    s_v[threadIdx.x + threadIdx.y * blockDim.x] = v[idx + idy * nx + idz * nx * ny];
    s_w[threadIdx.x + threadIdx.y * blockDim.x] = w[idx + idy * nx + idz * nx * ny];

    // Update velocity field
    u[idx + idy * nx + idz * nx * ny] += dt * (inv_dx2 * (s_u[threadIdx.x + 1 + threadIdx.y * blockDim.x] - 2.0f * s_u[threadIdx.x + threadIdx.y * blockDim.x] + s_u[threadIdx.x - 1 + threadIdx.y * blockDim.x]) +
                                               inv_dy2 * (s_v[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_v[threadIdx.x + threadIdx.y * blockDim.x] + s_v[threadIdx.x + (threadIdx.y - 1) * blockDim.x]) +
                                               inv_dz2 * (s_w[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_w[threadIdx.x + threadIdx.y * blockDim.x] + s_w[threadIdx.x + (threadIdx.y + 1) * blockDim.x]));
    v[idx + idy * nx + idz * nx * ny] += dt * (inv_dx2 * (s_u[threadIdx.x + 1 + threadIdx.y * blockDim.x] - 2.0f * s_u[threadIdx.x + threadIdx.y * blockDim.x] + s_u[threadIdx.x - 1 + threadIdx.y * blockDim.x]) +
                                               inv_dy2 * (s_v[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_v[threadIdx.x + threadIdx.y * blockDim.x] + s_v[threadIdx.x + (threadIdx.y - 1) * blockDim.x]) +
                                               inv_dz2 * (s_w[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_w[threadIdx.x + threadIdx.y * blockDim.x] + s_w[threadIdx.x + (threadIdx.y + 1) * blockDim.x]));
    w[idx + idy * nx + idz * nx * ny] += dt * (inv_dx2 * (s_u[threadIdx.x + 1 + threadIdx.y * blockDim.x] - 2.0f * s_u[threadIdx.x + threadIdx.y * blockDim.x] + s_u[threadIdx.x - 1 + threadIdx.y * blockDim.x]) +
                                               inv_dy2 * (s_v[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_v[threadIdx.x + threadIdx.y * blockDim.x] + s_v[threadIdx.x + (threadIdx.y - 1) * blockDim.x]) +
                                               inv_dz2 * (s_w[threadIdx.x + threadIdx.y * blockDim.x] - 2.0f * s_w[threadIdx.x + threadIdx.y * blockDim.x] + s_w[threadIdx.x + (threadIdx.y + 1) * blockDim.x]));

    // Remove the synchronization barrier
}
