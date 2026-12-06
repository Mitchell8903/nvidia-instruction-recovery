// task: Compute `float` magnetic diffusivity for resistive MHD.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input float array representing some vector field
// bounds: u is a 3D array with dimensions [nx, ny, nz]
// launch: (nx/32+1) x (ny/32+1) x (nz/32+1)
extern "C" __global__ void kernel_entry(float* u, float* diffusivity, int nx, int ny, int nz) {
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 32 + threadIdx.y;
    const int z = blockIdx.z * 32 + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    __shared__ float u_sh[32][32][3];
    u_sh[threadIdx.x][threadIdx.y][0] = u[z * nx * ny + y * nx + x];

    if (threadIdx.z == 1) {
        u_sh[threadIdx.x][threadIdx.y][1] = u[(z + 1) * nx * ny + y * nx + x];
    }

    __syncthreads();

    float diff = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx_idx = x + dx;
                int ny_idx = y + dy;
                int nz_idx = z + dz;

                if (nx_idx >= 0 && nx_idx < nx && ny_idx >= 0 && ny_idx < ny && nz_idx >= 0 && nz_idx < nz) {
                    diff += u[nz_idx * nx * ny + ny_idx * nx + nx_idx] - u[z * nx * ny + y * nx + x];
                }
            }
        }
    }

    diffusivity[z * nx * ny + y * nx + x] = diff;
}
