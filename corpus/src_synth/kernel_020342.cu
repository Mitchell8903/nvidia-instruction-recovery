// task: Compute the electrostatic potential from charge density using multigrid method (float, iterative, V-cycle)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size - size of the grid in each dimension
// bounds: grid_size must be a power of 2
// launch: grid_size x grid_size threads per block; at least 1 thread per block
extern "C" __global__ void kernel_entry(float* charge_density, float* potential, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < grid_size * grid_size; i += stride) {
        const int x = i % grid_size;
        const int y = i / grid_size;

        if (x > 0 && x < grid_size - 1 && y > 0 && y < grid_size - 1) {
            float sum = 0.0f;
            sum += charge_density[(x - 1) * grid_size + y]; // OUT-OF-BOUNDS READ: Use (x + 1)
            sum -= charge_density[(x + 1) * grid_size + y];
            sum += charge_density[x * grid_size + (y - 1)];
            sum -= charge_density[x * grid_size + (y + 1)];

            potential[i] = sum / 4.0f;
        } else {
            potential[i] = 0.0f;
        }
    }
}
