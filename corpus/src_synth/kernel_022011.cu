// task: Perform a block-level copy of parent chromosomes for crossover.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_parent: input parent chromosome array, dst_child: output child chromosome array, num_chromosomes: number of chromosomes to process
// bounds: src_parent and dst_child must be allocated and accessible by the device with at least num_chromosomes elements each
// launch: grid size should match the number of chromosomes per block; block size should match the number of parent/child pairs per thread

extern "C" __global__ void kernel_entry(char *src_parent, char *dst_child, int num_chromosomes) {
    int chromosome_id = blockIdx.x + blockDim.x * gridDim.x;

    if (chromosome_id < num_chromosomes) {
        // Perform block-level copy of parent chromosomes for crossover
        for (int i = 0; i < blockDim.x; ++i) {
            dst_child[chromosome_id * blockDim.x + i] = src_parent[chromosome_id * blockDim.x + i];
        }
    }

    __syncthreads();
}
