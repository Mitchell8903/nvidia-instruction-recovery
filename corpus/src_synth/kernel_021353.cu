// task: Employed bee phase: greedily select better food sources for float values
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* old_positions, float* fitness_values, float* new_positions, int population_size, int dimension) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= population_size) return;

    int best_idx = idx;
    float best_fitness = fitness_values[idx];

    for (int i = 0; i < population_size; ++i) {
        if (i == idx) continue;
        bool is_better = true;
        for (int j = 0; j < dimension; ++j) {
            float old_pos = old_positions[i * dimension + j];
            float new_pos = new_positions[idx * dimension + j];
            if ((old_pos - new_pos) * (old_pos - new_pos) > (best_fitness - fitness_values[idx])) {
                is_better = false;
                break;
            }
        }
        if (is_better && fitness_values[i] > best_fitness) {
            best_idx = i;
            best_fitness = fitness_values[i];
        }
    }

    if (idx % 2 == 0) __syncthreads();

    for (int j = 0; j < dimension; ++j) {
        new_positions[idx * dimension + j] = old_positions[best_idx * dimension + j];
    }
}
