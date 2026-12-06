// task: One-point crossover on bitstring chromosomes, one chromosome per warp, using __shfl_xor_sync.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned int shuffle_xor_sync(unsigned mask, unsigned int val) {
    return __shfl_xor_sync(mask, val, 1);
}

extern "C" __global__ void kernel_entry(char* population, char* offspring, int population_size, int chromosome_length) {
    unsigned int tid = threadIdx.x;
    unsigned int wid = blockIdx.x * blockDim.x + threadIdx.x;

    if (wid >= population_size) {
        return;
    }

    unsigned int parent1_idx = __shfl_xor_sync(0xffffffff, wid, 1);
    if (parent1_idx >= population_size) {
        return;
    }

    for (int i = 0; i < chromosome_length; ++i) {
        unsigned int bit_position = i % 8;
        unsigned int byte_offset = i / 8;

        char parent1_bit = (population[parent1_idx * chromosome_length + byte_offset] >> bit_position) & 1;
        // Removed __syncthreads() here
        char offspring_bit = (population[wid * chromosome_length + byte_offset] >> bit_position) & 1;

        if (parent1_bit != offspring_bit) {
            offspring[wid * chromosome_length + byte_offset] ^= (1 << bit_position);
        }
    }
}
