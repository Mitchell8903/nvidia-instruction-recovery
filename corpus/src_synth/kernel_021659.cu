// task: Apply one-point crossover for float population, generating offspring out-of-place.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parents: input parent population, offspring: output offspring population, crossover_point: single point of crossover
// bounds: parents is 2D array with dimensions [population_size x chromosome_length], crossover_point is in the range [0, chromosome_length)
// launch: gridDim.x * blockDim.x should equal population_size

extern "C" __global__ void kernel_entry(float* parents, float* offspring, int* crossover_points, int population_size, int chromosome_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= population_size) return;

    const int parent1_idx = 2 * idx;
    const int parent2_idx = parent1_idx + 1;

    for (int i = 0; i < chromosome_length; ++i) {
        __syncthreads(); // Add synchronization barrier here
        if (i < crossover_points[idx]) {
            offspring[parent1_idx + i] = parents[parent1_idx + i];
            offspring[parent2_idx + i] = parents[parent2_idx + i];
        } else {
            offspring[parent1_idx + i] = parents[parent2_idx + i];
            offspring[parent2_idx + i] = parents[parent1_idx + i];
        }
    }
}
