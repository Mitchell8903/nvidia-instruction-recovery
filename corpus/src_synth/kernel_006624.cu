// task: Calculate grid-based electrostatic potential (float, iterative solver).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size: size of the 3D grid
// bounds: grid_size is positive and constant
// launch: any valid grid and block configuration

extern "C" __global__ void kernel_entry(float* potential, float* charges, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size * grid_size * grid_size) {
        long long x = idx / (grid_size * grid_size);
        long long y = (idx / grid_size) % grid_size;
        long long z = idx % grid_size;

        float total_potential = 0.0f;
        for (long long dx = -1; dx <= 1; ++dx) {
            for (long long dy = -1; dy <= 1; ++dy) {
                for (long long dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    long long nx = x + dx;
                    long long ny = y + dy;
                    long long nz = z + dz;

                    // OOB READ INJECTION
                    if (nx >= 0 && nx < grid_size && ny >= 0 && ny < grid_size && nz >= 0 && nz < grid_size) {
                        float distance = sqrtf(dx * dx + dy * dy + dz * dz);
                        total_potential += charges[(nx + 1) * grid_size * grid_size + (ny + 1) * grid_size + (nz + 1)] / distance; // Shifted read index by +1
                    }
                }
            }
        }

        potential[idx] = total_potential;
    }
}
