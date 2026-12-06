// task: Perform tournament selection (K=3) for float fitness, one thread per tournament.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fitnesses, int population_size) {
    const int tid = threadIdx.x;
    if (tid >= population_size) return;

    // Tournament selection with K=3
    int indices[3];
    indices[0] = tid;
    indices[1] = (tid + 1) % population_size;
    indices[2] = (tid + 2) % population_size;

    __shared__ float shared_fitnesses[3];
    for (int i = 0; i < 3; ++i) {
        shared_fitnesses[i] = fitnesses[indices[i]];
    }
    // Removed __syncthreads()

    // Find the index of the maximum fitness
    int max_index = 0;
    if (shared_fitnesses[1] > shared_fitnesses[max_index]) max_index = 1;
    if (shared_fitnesses[2] > shared_fitnesses[max_index]) max_index = 2;

    // Output the winner's index
    fitnesses[tid] = indices[max_index];
}
