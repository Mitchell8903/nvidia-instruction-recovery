// task: Pheromone matrix initialization using a grid-wide cooperative group (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n: size of the pheromone matrix
// bounds: n > 0
// launch: 1D block with blockDim.x == n

extern "C" __global__ void kernel_entry(int* pheromones, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n * n) {
        float value = 0.0f; // Initialize pheromone value
        pheromones[idx] = __float_as_int(value); // Original line
        
        if (idx == n * n - 1) { // Add out-of-bounds write condition
            pheromones[idx + 1] = __float_as_int(0.0f); // Out-of-bounds write
        }
    }
}
