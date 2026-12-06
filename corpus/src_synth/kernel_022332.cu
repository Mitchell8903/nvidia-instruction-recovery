// task: Perform element-wise pheromone evaporation for upper triangle (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromones [input/output]: float array of pheromone values
// bounds: grid size matches pheromones dimensions; block size determines stride
// launch: 1D grid, 1D block; block size must be less than or equal to sqrt(grid size)
extern "C" __global__ void kernel_entry(float* pheromones) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;

    // Compute the upper triangle bounds
    for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
        int row = i / size;
        int col = i % size;
        if (row >= col) continue;

        pheromones[i + 1] *= 0.9f; // Evaporate the pheromone with out-of-bounds read
    }
}
