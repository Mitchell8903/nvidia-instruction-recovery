// task: Apply `float` boundary conditions to a 3D Eulerian hydrodynamics grid (periodic).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u - input/output array of hydrodynamics values, shape (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

extern "C" __global__ void kernel_entry(float* u, int nx, int ny, int nz) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                    (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    if (idx < 0 || idx >= nx * ny * nz) return; // Bounds check

    float* u_x = u + idx;
    float* u_y = u_x + nx * ny;
    float* u_z = u_y + nx * ny;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Periodic boundary conditions
    u_x[-1] = u_x[nx - 1]; // Race condition: read before write
    __syncthreads();
    u_y[-nx] = u_y[(ny - 1) * nx];
    u_y[ny * nx] = u_y[0];

    u_z[-nx * ny] = u_z[((nz - 1) * ny + ny - 1) * nx];
    u_z[nx * ny * nz] = u_z[0];
}
