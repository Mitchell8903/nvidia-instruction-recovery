// task: Apply pheromone scaling based on iteration number (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pheromones - double pointer to pheromone array, iterations - int representing current iteration
// bounds: pheromones is a 1D array of doubles, iterations is non-negative
// launch: at least one block with enough threads for the size of the pheromone array

__device__ double clamp(double value, double min_val, double max_val) {
    return fmax(fmin(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(double* pheromones, int iterations, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Removed bounds check
    double scale_factor = 1.0 - (iterations / 100.0); // Example scaling factor
    pheromones[idx] = clamp(pheromones[idx] * scale_factor, 0.0, 1.0);
}
