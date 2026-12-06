// task: Select parents from a pre-sorted population by fitness (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pop[0:N][0:2] - input population of [fitness, index]
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double* pop, int* parents, long long N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double max_fitness = -1.0;
    int max_index = -1;

    // Grid-stride loop to find the maximum fitness
    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        if (pop[i] > max_fitness) {
            max_fitness = pop[i];
            max_index = static_cast<int>(i);
        }
    }

    // Ensure all threads have the same values
    __syncthreads();

    // Remove the conditional check to introduce WAW race
    parents[idx] = max_index;
}
