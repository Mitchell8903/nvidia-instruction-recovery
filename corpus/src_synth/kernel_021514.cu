// task: Evaluate float fitness for salp positions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* positions - array of position floats
// bounds: gridDim.x * blockDim.x == number of elements in positions
// launch: 1D grid, 1D block size

__device__ float evaluate_fitness(float pos) {
    // Example fitness function: return the sine of the position
    return sinf(pos);
}

extern "C" __global__ void kernel_entry(float* positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float pos = positions[idx];
    float fitness = evaluate_fitness(pos);

    // Write back the fitness value to a shared or global memory location
    // for further processing
    positions[idx] = fitness;  // Out-of-bounds write here: idx is equal to gridDim.x * blockDim.x
}
