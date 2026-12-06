// task: Insert mutation on int chromosomes, moving a gene to a random new position.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chrom: input/output chromosome data (int*), len: length of the chromosome (int), seed: seed for random number generation (unsigned int)
// bounds: chrom must be allocated and accessible by all threads, 0 <= len <= INT_MAX, seed is a valid unsigned integer
// launch: grid stride loop over all elements in chrom

__device__ int get_random_index(unsigned int* state, int max) {
    *state = (*state * 1103515245 + 12345) & 0xFFFFFFFF;
    return (*state % (max + 1));
}

extern "C" __global__ void kernel_entry(int* chrom, int len, unsigned int seed) {
    extern __shared__ int shared_chrom[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < len) {
        shared_chrom[tid] = chrom[gid];
    }
    __syncthreads();

    // Mutate the chromosome
    if (gid < len) {
        int random_index = get_random_index(&seed, len - 1);
        int temp = shared_chrom[random_index];
        shared_chrom[random_index + 1] = shared_chrom[tid]; // Out-of-bounds write
        shared_chrom[tid] = temp;
    }

    // Write back to global memory
    if (gid < len) {
        chrom[gid] = shared_chrom[tid];
    }
}
