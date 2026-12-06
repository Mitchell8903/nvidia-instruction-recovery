// task: Two point crossover for int chromosomes, where crossover points are generated warp-wide.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* parent1, int* parent2, int* child1, int* child2, int* crossover_points, int chromosome_length) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int i = tid; i < chromosome_length; i += total_threads) {
        if (i < crossover_points[bid]) {
            child1[i] = parent1[i];
            child2[i] = parent2[i];
        } else {
            child1[i] = parent2[i];
            child2[i] = parent1[i];
        }
    }

    __syncthreads(); // Missing synchronization barrier
}
