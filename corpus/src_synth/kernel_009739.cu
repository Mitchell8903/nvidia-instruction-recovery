// task: Perform parallel string hashing using `int8` characters (int8, FNV-1a)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of int8_t strings, lengths: corresponding lengths of each string, result: output hash values
// bounds: data and lengths are of the same size, no negative or out-of-bounds indices
// launch: kernel must be launched with at least as many blocks as there are strings, block size should accommodate multiple strings per thread

extern "C" __global__ void kernel_entry(int8_t* data, int* lengths, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int len = lengths[idx];
    if (len <= 0) {
        result[idx] = 0;
        return;
    }

    int hash = 2166136261; // FNV-1a prime
    for (int i = 0; i < len; ++i) {
        hash ^= data[idx * blockDim.x + threadIdx.x * len + i];
        hash *= 16777619;
    }
    result[idx] = hash;
}
