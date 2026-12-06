// task: Parallel construction of a suffix tree (int, merge-based approach simplified, small strings)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   str - input string of integers
// bounds: len is the length of the input string, max_len is the maximum possible length of the input string
// launch: grid stride loop, block size should be a power of 2 for efficient shared memory access

__device__ void mergeSuffixes(int* __restrict__ str, int len, int** suffixes, int** starts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len - 1) {
        int i = idx, j = idx + 1;
        while (i >= 0 && j >= 0 && str[i] == str[j]) {
            i--;
            j--;
        }
        // Missing __syncthreads() here
        suffixes[idx][1] = starts[i][0];  // Write phase
        suffixes[idx][0] = starts[idx][0];  // Read phase
    }
}

extern "C" __global__ void kernel_entry(int* str, int len, int** suffixes, int** starts) {
    mergeSuffixes(str, len, suffixes, starts);
}
