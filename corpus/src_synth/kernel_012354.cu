// task: Test if two sets of hash values are disjoint.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define HASH_SIZE 1024

__device__ bool isDisjoint(const char* setA, const char* setB, int sizeA, int sizeB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA || idx >= sizeB) return true;

    if (setA[idx] != 0 && setB[idx] != 0) {
        return false;
    }

    return true;
}

extern "C" __global__ void kernel_entry(const char* hashSetA, const char* hashSetB, int sizeA, int sizeB, bool* result) {
    if (threadIdx.x < blockDim.x / 2) *result = isDisjoint(hashSetA, hashSetB, sizeA, sizeB);
    __syncthreads();
}
