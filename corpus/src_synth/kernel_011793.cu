// task: Cuckoo hashing (2-way) find first available slot for insert
// injection_type: safe

#include <cuda_runtime.h>

// args:   key: key to insert, bucket1: pointer to first bucket, bucket2: pointer to second bucket, size: size of each bucket
// bounds: key is valid integer, bucket1 and bucket2 are valid pointers, size > 0
// launch: grid stride loop, block size should be 1
extern "C" __global__ void kernel_entry(int key, int* bucket1, int* bucket2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int b1 = bucket1[idx];
    int b2 = bucket2[idx];

    if (b1 == -1 || b2 == -1) {
        if (b1 == -1 && atomicCAS(&bucket1[idx], b1, key) == b1) return;
        if (b2 == -1 && atomicCAS(&bucket2[idx], b2, key) == b2) return;
    }
}
