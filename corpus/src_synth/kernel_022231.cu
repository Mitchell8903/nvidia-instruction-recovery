// task: Two point crossover on float chromosomes, with cooperative groups managing parent access.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   parents: Pointer to parent chromosomes (float)
// bounds: parents points to an array of at least 2 * chromosome_length floats
// launch: grid size = (num_parents + block_size - 1) / block_size, block size must be even

extern "C" __global__ void kernel_entry(float* parents, int chromosome_length, unsigned int seed) {
    __shared__ float shared_parent[2];

    int parent_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (parent_index >= chromosome_length * 2) return;

    // Load parents into shared memory
    int parent_id = parent_index / chromosome_length;
    int gene_index = parent_index % chromosome_length;
    __syncthreads();
    shared_parent[threadIdx.x] = parents[parent_id * chromosome_length + gene_index];

    // Write back to global memory before synchronization
    parents[parent_id * chromosome_length + gene_index] = shared_parent[threadIdx.x];

    __syncthreads();

    // Perform crossover using cooperative groups
    if (threadIdx.x < blockDim.x / 2) {
        float temp = shared_parent[threadIdx.x];
        shared_parent[threadIdx.x] = shared_parent[threadIdx.x + blockDim.x / 2];
        shared_parent[threadIdx.x + blockDim.x / 2] = temp;
    }
}
