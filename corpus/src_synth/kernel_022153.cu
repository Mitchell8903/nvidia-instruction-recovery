// task: Select parents using a density-based selection for multi-objective optimization (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *population: input population of individuals, each represented as a vector of objectives
// bounds: population is accessed with indices [i][j] where i is the individual index and j is the objective index
// launch: grid-stride loop over individuals
extern "C" __global__ void kernel_entry(float *population, int pop_size, int num_objs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    // Example density-based selection logic
    float density_sum = 0.0f;
    for (int j = 0; j <= num_objs; ++j) { // Injected out-of-bounds READ here
        density_sum += population[idx * num_objs + j];
    }

    // Normalize density
    if (density_sum == 0.0f) return;

    float normalized_density = density_sum / pop_size;
    float threshold = normalized_density * (idx / (float)(pop_size - 1));

    // Select parent based on density threshold
    for (int j = 0; j < num_objs; ++j) {
        if (population[idx * num_objs + j] > threshold) {
            // Perform selection logic here, e.g., mark individual as selected
            break;
        }
    }

    __syncthreads();
}
