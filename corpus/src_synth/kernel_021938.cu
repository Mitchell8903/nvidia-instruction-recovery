// task: Perform a batched crossover operation on multiple groups of float parents.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   parents - input array of float parents, shape (batch_size, num_parents)
// bounds: batch_size > 0, num_parents is even
// launch: gridDim.x * blockDim.x >= batch_size

extern "C" __global__ void kernel_entry(float* parents, int batch_size, int num_parents) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx < batch_size) {
        for (int i = 0; i <= num_parents / 2; ++i) { // Modified: change '<' to '<='
            float parent1 = parents[batch_idx * num_parents + i];
            float parent2 = parents[batch_idx * num_parents + i + num_parents / 2];
            // Perform crossover operation
            float child = (parent1 + parent2) * 0.5f;
            // Store result (example: store in the first half of the array)
            parents[batch_idx * num_parents + i] = child; // Modified: remove bounds check on 'i'
        }
    }
}
