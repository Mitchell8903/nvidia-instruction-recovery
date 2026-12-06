// task: Generate a list of all possible PTM combinations for a peptide (int, bitmask iteration)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   peptide_length (int): length of the peptide
// bounds: 1 <= peptide_length <= 64
// launch: grid size should be at least 1, block size can be 1 to any value

__device__ void generate_combinations(int* ptm_list, int* output, int index, int current_mask) {
    if (index == 0) {
        for (int i = 0; i < 32; ++i) {
            output[index] = i;
            generate_combinations(ptm_list, output, index + 1, current_mask | (1 << i));
        }
    } else if (index <= 32) { // Change "<" to "<=" to introduce out-of-bounds read
        for (int i = 0; i < 32; ++i) {
            if ((current_mask & (1 << i)) == 0) {
                output[index] = i;
                generate_combinations(ptm_list, output, index + 1, current_mask | (1 << i));
            }
        }
    } else {
        int peptide_length = *ptm_list;
        for (int i = 0; i < peptide_length; ++i) {
            output[index] = i;
            generate_combinations(ptm_list, output, index + 1, current_mask | (1 << i));
        }
    }
}

extern "C" __global__ void kernel_entry(int* ptm_list, int* output, int peptide_length) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    int combination_count = (1 << peptide_length);
    if (thread_id < combination_count) {
        generate_combinations(ptm_list, output, 0, 0);
    }
}
