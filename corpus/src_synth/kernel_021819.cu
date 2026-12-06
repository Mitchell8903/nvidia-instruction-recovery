// task: Generate three distinct random indices for DE mutation for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   population_size (int), individual_index (int)
// bounds: 0 <= population_size > 1, 0 <= individual_index < population_size
// launch: one thread per individual

extern "C" __global__ void kernel_entry(int population_size, int* indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= population_size) return;

    __shared__ int shared_indices[3];

    // Ensure each thread has a unique set of indices
    for (int i = 0; i < 3; ++i) {
        shared_indices[i] = idx + ((i * idx) % (population_size - 1));
    }

    // Bounds check and wrap around
    for (int i = 0; i < 3; ++i) {
        shared_indices[i] = (shared_indices[i] >= population_size) ? (shared_indices[i] % population_size) : shared_indices[i];
    }

    __syncthreads(); // Remove this barrier

    indices[idx * 3 + 0] = shared_indices[0];
    indices[idx * 3 + 1] = shared_indices[1];
    indices[idx * 3 + 2] = shared_indices[2];
}
