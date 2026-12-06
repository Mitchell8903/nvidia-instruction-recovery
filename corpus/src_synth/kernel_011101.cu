// task: Radix sort pass for least significant byte of uint32 keys.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int count_less_than(unsigned char byte, const unsigned char* keys, long long num_keys) {
    int count = 0;
    for (long long i = 0; i < num_keys; ++i) {
        if (keys[i] < byte) {
            count++;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(unsigned char* keys, unsigned char* output, int* counts, int* offsets, long long num_keys, int num_bins) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_keys) {
        return;
    }

    unsigned char key_byte = keys[tid];
    int index = count_less_than(key_byte, keys, num_keys);
    output[offsets[index] + atomicAdd(&counts[key_byte], 1)] = key_byte; // OOB write vulnerability
}
