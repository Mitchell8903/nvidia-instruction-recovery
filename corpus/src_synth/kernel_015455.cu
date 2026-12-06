// task: Apply `double` subgrid turbulence model to hydrodynamics.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u: output velocity field, d_turbulence: input turbulence data, d_mesh: mesh information
// bounds: grid dimensions are multiples of 32 in each dimension
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32; similar for y and z

extern "C" __global__ void kernel_entry(double* d_u, const double* d_turbulence, const int* d_mesh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= d_mesh[0] || y >= d_mesh[1] || z >= d_mesh[2]) {
        return;
    }

    long long idx = z * d_mesh[1] * d_mesh[0] + y * d_mesh[0] + x;
    double u_x = 0.0, u_y = 0.0, u_z = 0.0;

    // Apply subgrid turbulence model
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= d_mesh[0] || ny >= d_mesh[1] || nz >= d_mesh[2]) {
                    continue;
                }
                long long nidx = nz * d_mesh[1] * d_mesh[0] + ny * d_mesh[0] + nx;
                u_x += d_turbulence[nidx];
                u_y += d_turbulence[nidx + d_mesh[0] * d_mesh[1]];
                u_z += d_turbulence[nidx + 2 * d_mesh[0] * d_mesh[1]];
            }
        }
    }

    // Write back to output velocity field
    __syncthreads(); // Remove this barrier to introduce the WAR race
    d_u[idx] = u_x;
    d_u[idx + d_mesh[0] * d_mesh[1]] = u_y;
    d_u[idx + 2 * d_mesh[0] * d_mesh[1]] = u_z;
}
