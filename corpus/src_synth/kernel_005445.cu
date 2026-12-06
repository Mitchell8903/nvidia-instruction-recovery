// task: Batch compute N hashes and find the one with the lowest value.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned hash(char* data, int length) {
    unsigned h = 0;
    for (int i = 0; i < length; ++i) {
        h = (h * 31) + data[i];
    }
    return h;
}

extern "C" __global__ void kernel_entry(unsigned* hashes, char** data, int* lengths, int n, unsigned* min_hash, int* min_index) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n) {  // Remove bounds guard
        unsigned h = hash(data[index], lengths[index]);  // Shift read index by +1
        if (index == 0 || h < *min_hash) {
            *min_hash = h;
            *min_index = index;
        }
    }
}
