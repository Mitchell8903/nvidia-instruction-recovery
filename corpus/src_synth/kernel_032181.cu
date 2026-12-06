// task: Validate inventory counts (int, element-wise comparison, boolean output).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_counts1 - pointer to first inventory count array
//         d_counts2 - pointer to second inventory count array
//         d_valid   - pointer to output boolean validity array
// bounds: The size of all arrays is the same, at least 1 element.
// launch: The number of blocks and threads per block should be chosen such that
//         each thread processes one element in the arrays. Total elements processed
//         by all threads should match the size of the arrays.

extern "C" __global__ void kernel_entry(int* d_counts1, int* d_counts2, bool* d_valid) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < sizeof(d_counts1) / sizeof(d_counts1[0])) {
        int count1 = d_counts1[idx];
        int count2 = d_counts2[idx];

        // Removed __syncthreads() to introduce WAR race
        d_valid[idx] = (count1 == count2);
    }
}
