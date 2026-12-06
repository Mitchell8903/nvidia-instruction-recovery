// task: Batched intersection of multiple pairs of unsorted int arrays using hash tables.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* array1, const int* array2,
    const int* lengths1, const int* lengths2,
    int* result,
    int num_pairs) {

    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= num_pairs) {
        return;
    }

    const int len1 = lengths1[pair_idx];
    const int len2 = lengths2[pair_idx];

    for (int i = 0; i < len1; ++i) {
        for (int j = 0; j < len2; ++j) {
            if (array1[pair_idx * len1 + i] == array2[pair_idx * len2 + j]) {
                result[pair_idx * len1 + i] = 1;
                break;
            }
        }
    }
}
