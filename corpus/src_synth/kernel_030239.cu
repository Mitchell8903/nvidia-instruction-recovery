// task: FDTD 3D Ex update with point source (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ex: electric field x component grid (output), ey: electric field y component grid (output), ez: electric field z component grid (output),
//         hx: magnetic field x component grid, hy: magnetic field y component grid, hz: magnetic field z component grid,
//         src_x: source position x, src_y: source position y, src_z: source position z, src_val: source value
// bounds: ex, ey, ez, hx, hy, hz grids are of size (nx, ny, nz), source is within grid bounds
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

__device__ void updateEx(float* ex, float* ey, float* ez, const float* hx, const float* hy, const float* hz,
                        int nx, int ny, int nz, int src_x, int src_y, int src_z, float src_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz) return;

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }

    ex[i + j * nx + k * nx * ny] += src_val * hx[i + j * nx + k * nx * ny];
}

extern "C" __global__ void kernel_entry(float* ex, float* ey, float* ez,
                                        const float* hx, const float* hy, const float* hz,
                                        int nx, int ny, int nz,
                                        int src_x, int src_y, int src_z, float src_val) {
    updateEx(ex, ey, ez, hx, hy, hz, nx, ny, nz, src_x, src_y, src_z, src_val);
}
