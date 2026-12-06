// task: Evaluate fitness of float chromosomes with a bias towards central values.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chromosomes - input float array of size [gridSize * blockDim.x]
// bounds: gridSize and blockDim.x are positive integers
// launch: gridDim.x * blockDim.x must match the number of chromosomes

__device__ float evaluate_fitness(float value) {
    const float center = 0.5f;
    return 1.0f - fabs(value - center);
}

extern "C" __global__ void kernel_entry(const float* chromosomes, float* fitnesses) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= gridDim.x * blockDim.x) return;

    fitnesses[global_idx] = evaluate_fitness(chromosomes[global_idx]);
}
