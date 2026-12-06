// task: Compute grid-wide count of distinct int32 values using a hash table and cooperative groups.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;
    const int gsize = gridDim.x * blockDim.x;

    __shared__ int shared_hash[1024];
    for (int i = tid; i < 1024; ++i) {
        shared_hash[i] = -1;
    }
    __syncthreads();

    int local_count = 0;
    for (long long idx = bid * bdim + tid; idx < size; idx += gsize) {
        const int value = input[idx];
        int hash_value = value % 1024;
        while (shared_hash[hash_value] != -1 && shared_hash[hash_value] != value) {
            hash_value = (hash_value + 1) % 1024;
        }
        // WAW data race: plain non-atomic write instead of atomicCAS
        if (shared_hash[hash_value] == -1) {
            shared_hash[hash_value] = value; // Race here
            local_count++;
        }
    }

    __syncthreads();
    int global_count = 0;
    for (int i = tid; i < 1024; ++i) {
        global_count += shared_hash[i] != -1 ? 1 : 0;
    }

    output[bid] = global_count;
}
