// task: Perform a fused selection, crossover, and mutation for float individuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pop_size: population size, individual_len: length of each individual, parents: input parent population, children: output child population
// bounds: pop_size is a multiple of 32, individual_len <= 128
// launch: (pop_size / 32) x 1 blocks with 32 threads per block

extern "C" __global__ void kernel_entry(int pop_size, int individual_len, const float* parents, float* children) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    // Select parent
    int parent_idx = idx % 2 == 0 ? idx / 2 : idx / 2 + pop_size / 4;
    if (parent_idx < pop_size / 2) {
        for (int i = 0; i < individual_len; ++i) {
            children[idx * individual_len + i] = parents[parent_idx * individual_len + i];
        }
    } else {
        for (int i = 0; i < individual_len; ++i) {
            children[idx * individual_len + i] = parents[(parent_idx - pop_size / 4) * individual_len + i];
        }
    }

    // Crossover
    if (idx % 2 == 1 && idx > 0) {
        int parent1_idx = idx / 2;
        int parent2_idx = parent1_idx == pop_size / 4 ? 0 : parent1_idx - pop_size / 4;
        for (int i = 0; i < individual_len; ++i) {
            float temp = children[parent1_idx * individual_len + i];
            children[parent1_idx * individual_len + i] = children[parent2_idx * individual_len + i];
            children[parent2_idx * individual_len + i] = temp;
        }
    }

    // Mutation
    if (idx % 3 == 0) {
        for (int i = 0; i < individual_len; ++i) {
            children[idx * individual_len + i] += __sinf(idx * individual_len + i);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }
}
