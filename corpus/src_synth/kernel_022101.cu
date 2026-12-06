// task: Calculate fitness for bitstring chromosomes by counting specific bit patterns.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   bits - input bitstring data
// bounds: bits is a pointer to char array of length at least size * 8
// launch: threads per block should be a multiple of 32 for shared memory alignment

__device__ int count_pattern(char* bits, long long start, long long end, char pattern) {
    __shared__ char sh_bits[128];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < end) {
        sh_bits[tid] = bits[i];
    }
    // Removed the syncthreads here

    int count = 0;
    for (; i < end; i += blockDim.x) {
        count += __popc((sh_bits[tid & 127] >> (8 * (tid / 128))) & pattern);
    }
    return count;
}

extern "C" __global__ void kernel_entry(char* bits, long long size, char pattern, int* results) {
    long long start = blockIdx.x * blockDim.x + threadIdx.x;
    long long end = min(start + blockDim.x, size);

    int local_count = count_pattern(bits, start, end, pattern);
    // Removed the syncthreads here

    if (threadIdx.x == 0) {
        atomicAdd(results, local_count);
    }
}
