// task: Apply pheromone min-max bounds check and clamp (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pheromones - input/output array of pheromone values
// bounds: pheromones is a pointer to an array of floats with at least n elements
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* pheromones, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Remove bounds guard
        float minBound = 0.0f;
        float maxBound = 1.0f;
        
        __syncthreads();
        
        pheromones[idx] = fmaxf(fminf(pheromones[idx], maxBound), minBound);
        
        __syncthreads();
    }
}
