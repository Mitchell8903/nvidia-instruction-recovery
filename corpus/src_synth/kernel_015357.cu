// task: Calculate `float` halo concentration parameter.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const int* coords, const int num_points, const int grid_size, float* output) {
    // args:   input - pointer to input data array [float], coords - pointer to coordinate array [int], num_points - number of points [int], grid_size - size of the grid [int], output - pointer to output data array [float]
    // bounds: num_points >= 1, grid_size >= 1
    // launch: (num_points + blockDim.x - 1) / blockDim.x

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        int x = coords[idx * 3];
        int y = coords[idx * 3 + 1];
        int z = coords[idx * 3 + 2];

        // Bounds check for grid access
        if (x >= 0 && x < grid_size && y >= 0 && y < grid_size && z >= 0 && z < grid_size) {
            float halo_concentration = 0.0f;
            int count = 0;

            // Grid-stride loop to calculate concentration within the halo
            for (int dx = -1; dx <= 2; ++dx) { // Shifted +1
                for (int dy = -1; dy <= 2; ++dy) {
                    for (int dz = -1; dz <= 2; ++dz) {
                        int nx = x + dx;
                        int ny = y + dy;
                        int nz = z + dz;

                        // Bounds check for grid access
                        if (nx >= 0 && nx < grid_size && ny >= 0 && ny < grid_size && nz >= 0 && nz < grid_size) {
                            halo_concentration += input[nz * grid_size * grid_size + ny * grid_size + nx];
                            ++count;
                        }
                    }
                }
            }

            // Calculate concentration
            if (count > 0) {
                output[idx] = halo_concentration / count;
            } else {
                output[idx] = 0.0f; // Edge case where no neighbors are found
            }
        } else {
            output[idx] = 0.0f; // Invalid coordinate, set to 0
        }
    }
}
