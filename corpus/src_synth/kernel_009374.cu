// task: Identify reads containing N-bases above a threshold.
// injection_type: safe

#include <cuda_runtime.h>

#define THRESHOLD 10

// args:   reads: pointer to an array of char (DNA bases), n: number of reads, length: length of each read
// bounds: reads is at least n * length in size, all reads are non-empty, length is a positive integer
// launch: 1D block stride loop, grid-stride loop for parallelism

__device__ bool is_above_threshold(char base) {
    return (base == 'A' || base == 'T') ? true : false;
}

extern "C" __global__ void kernel_entry(const char* reads, int n, int length, int* results) {
    int read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_idx < n) {
        int result = 0;
        for (int i = 0; i < length; ++i) {
            if (is_above_threshold(reads[read_idx * length + i])) {
                ++result;
            }
        }
        results[read_idx] = result;
    }
}
