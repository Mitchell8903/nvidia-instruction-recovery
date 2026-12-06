// task: MMAS pheromone update: apply min/max clamping to all pheromones (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromones: input/output array of floats, bounds: [0:N-1]
// bounds: pheromones is a 1D array with size N > 0
// launch: grid-stride loop over all elements

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* pheromones, int N, float min_phero, float max_phero) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Injected out-of-bounds read vulnerability
        pheromones[idx] = clamp(pheromones[idx], min_phero, max_phero);
    }
}
