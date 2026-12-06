// task: Normalize float pheromone trail values to a range
// injection_type: safe

#include <cuda_runtime.h>

// args:   pheromones: input array of pheromone values
// bounds: pheromones is a valid pointer, pheromones_size > 0
// launch: grid-stride loop, block size up to 256

__device__ float minMax(float val, float low, float high) {
    if (val < low) return low;
    if (val > high) return high;
    return val;
}

extern "C" __global__ void kernel_entry(float* pheromones, int pheromones_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pheromones_size) return;

    float min_pher = pheromones[0];
    float max_pher = pheromones[0];

    for (long long i = 1; i < pheromones_size; ++i) {
        min_pher = min(min_pher, pheromones[i]);
        max_pher = max(max_pher, pheromones[i]);
    }

    __syncthreads();

    if (idx < pheromones_size) {
        pheromones[idx] = minMax((pheromones[idx] - min_pher) / (max_pher - min_pher), 0.0f, 1.0f);
    }
}
