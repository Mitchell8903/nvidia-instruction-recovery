// task: Uniform crossover on bitstring chromosomes, using pre-generated random masks.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_chromosomes (input/output): bitstring chromosomes to be crossed over
//        d_masks (input): pre-generated random masks for crossover
// bounds: 0 <= chromosome_index < num_chromosomes
// launch: num_threads = 2 * num_chromosomes
extern "C" __global__ void kernel_entry(char* d_chromosomes, char* d_masks, int num_chromosomes) {
    long long chromosome_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (chromosome_index >= num_chromosomes) return;

    const int mask_index = chromosome_index; // Assuming one mask per chromosome
    __shared__ char shared_mask[256];
    if (threadIdx.x < 128) {
        shared_mask[threadIdx.x] = d_masks[mask_index * 2 + threadIdx.x];
        shared_mask[threadIdx.x + 128] = d_masks[mask_index * 2 + 128 + threadIdx.x];
    }
    __syncthreads();

    const int chromosome_size = 256; // Assuming each chromosome is 256 bits
    for (int i = threadIdx.x; i < chromosome_size; i += blockDim.x) {
        char mask_bit = (shared_mask[i / 8] >> (i % 8)) & 1;
        if (mask_bit == 0) {
            d_chromosomes[chromosome_index * chromosome_size + i] ^= d_chromosomes[(chromosome_index + 1) % num_chromosomes * chromosome_size + i]; // Out-of-bounds write here
        }
    }
}
