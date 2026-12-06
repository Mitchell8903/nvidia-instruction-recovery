// task: MoM compute surface current distribution (complex float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x - number of cells in x direction
// bounds: gridDim.x > 0
// launch: (gridDim.x, 1)
extern "C" __global__ void kernel_entry(int gridDimX, float *cell_currents) {
    int cell_idx = blockIdx.x;
    if (cell_idx >= gridDimX) return;

    float surface_current = 0.0f;

    // Compute surface current for the cell
    for (int i = -1; i <= 1; ++i) {
        int neighbor_idx = cell_idx + i;
        if (neighbor_idx < 0 || neighbor_idx >= gridDimX) continue;

        // Distance metric (simple Manhattan distance)
        float dist = abs(neighbor_idx - cell_idx);

        // Activation function (simple inverse distance)
        float activation = 1.0f / (dist + 1.0f);

        // Accumulate surface current
        surface_current += cell_currents[neighbor_idx] * activation;
    }

    // Store the computed surface current in shared memory
    __shared__ float shared_surface_current;
    shared_surface_current = surface_current;
    __syncthreads();

    // Write the result back to global memory
    if (blockIdx.x == 0) {
        cell_currents[cell_idx] = shared_surface_current;
    }
}
