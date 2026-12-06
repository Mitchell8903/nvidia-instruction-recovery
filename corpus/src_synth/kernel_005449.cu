// task: Hash N messages, where each message is a concatenation of two global memory buffers.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned int hash_function(unsigned int key) {
    key = (key ^ 61) ^ (key >> 16);
    key = key + (key << 3);
    key = key ^ (key >> 4);
    key = key * 0x27d4eb2d;
    key = key ^ (key >> 15);
    return key;
}

extern "C" __global__ void kernel_entry(char* messages, char* data1, char* data2, int n, int m, unsigned int* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long key = 0;
        for (int i = 0; i < m; ++i) {
            key += data1[idx * m + i] << (i * 8);
            key += data2[idx * m + i] << ((i + m) * 8);
        }
        // Remove the __syncthreads() here
        results[idx] = hash_function(key);
    }
}
