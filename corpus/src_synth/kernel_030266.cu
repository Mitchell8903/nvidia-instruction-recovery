// task: FDTD 3D Ex update with fused source term and material update (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define CHECK_BOUNDS(x, lower, upper) ((x) >= (lower) && (x) < (upper))

extern "C" __global__ void kernel_entry(float* E, float* H, float* src, int nx, int ny, int nz, int src_idx_x, int src_idx_y, int src_idx_z, float dt, float dx, float dy, float dz) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    const int src_idx = src_idx_x + src_idx_y * nx + src_idx_z * nx * ny;
    float source_term = 0.0f;
    if (CHECK_BOUNDS(ix, src_idx_x - 1, src_idx_x + 1) && CHECK_BOUNDS(iy, src_idx_y - 1, src_idx_y + 1) && CHECK_BOUNDS(iz, src_idx_z - 1, src_idx_z + 1)) {
        source_term = dt * (src[src_idx] + src[src_idx + 1] + src[src_idx + nx] + src[src_idx + nx * ny]);
    }

    float Ex_new = E[ix + iy * nx + iz * nx * ny];
    float Hy_new = H[ix + iy * nx + iz * nx * ny];

    if (ix > 0) {
        Ex_new -= dt / dx * (H[ix - 1 + iy * nx + iz * nx * ny] - H[ix + iy * nx + iz * nx * ny]);
    }
    if (iy > 0) {
        Ex_new -= dt / dy * (H[ix + (iy - 1) * nx + iz * nx * ny] - H[ix + iy * nx + iz * nx * ny]);
    }
    if (iz > 0) {
        Ex_new -= dt / dz * (H[ix + iy * nx + (iz - 1) * nx * ny] - H[ix + iy * nx + iz * nx * ny]);
    }

    Hy_new += dt / dx * (Ex_new - E[ix + iy * nx + iz * nx * ny]);

    // Introduce WAW data race by removing atomicity
    Ex_new = ix;  // Multiple threads will write to this address with different values
    Hy_new = iy;

    E[ix + iy * nx + iz * nx * ny] = Ex_new + source_term;
    H[ix + iy * nx + iz * nx * ny] = Hy_new;
}
