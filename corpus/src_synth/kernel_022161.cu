// task: Select parents using a fitness-proportionate method with a scaled fitness function (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parent_ids: output array for selected parent indices, fitnesses: input array of fitness values, num_parents: number of parents to select
// bounds: num_parents <= 1024
// launch: gridDim.x * blockDim.x >= num_parents

extern "C" __global__ void kernel_entry(int* parent_ids, const float* fitnesses, int num_parents) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_parents) {
        int max_index = 0;
        float max_fitness = 0.0f;

        // Find the index with the maximum fitness
        for (int i = 0; i < num_parents; ++i) {
            if (fitnesses[i] > max_fitness) {
                __syncthreads(); // Remove this barrier to introduce a raw race
                max_fitness = fitnesses[i];
                max_index = i;
            }
        }

        parent_ids[tid] = max_index;
    }
}
