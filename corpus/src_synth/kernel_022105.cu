// task: Evaluate fitness of int chromosomes for a scheduling problem, minimizing conflicts.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* chromosomes, int* fitness, int chromosome_size, int num_chromosomes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_chromosomes) return;

    int current_fitness = 0;
    for (int i = 0; i <= chromosome_size - 1; ++i) { // Shift read index by +1
        for (int j = i + 1; j < chromosome_size; ++j) {
            if (chromosomes[idx * chromosome_size + i] == chromosomes[idx * chromosome_size + j]) {
                current_fitness++;
            }
        }
    }

    fitness[idx] = current_fitness;
}
