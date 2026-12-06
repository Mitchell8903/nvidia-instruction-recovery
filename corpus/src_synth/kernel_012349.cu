// task: Difference of two sets where elements are represented by their hash values (A \ B).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a_hashes: input array of hash values for set A, b_hashes: input array of hash values for set B, result: output array to store the difference, lenA: length of set A, lenB: length of set B
// bounds: 0 <= i < lenA, 0 <= j < lenB
// launch: grid stride loop over a_hashes

__device__ bool contains(const int* hashes, int len, int hash) {
    for (int i = 0; i < len; ++i) {
        if (hashes[i] == hash) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* a_hashes, const int* b_hashes, int* result, int lenA, int lenB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    int hash = a_hashes[idx];
    if (!contains(b_hashes, lenB, hash)) {
        // Injected WAW data race: non-atomic write instead of atomicAdd
        result[0] = hash;  // Remove the conditional and use a single slot
    }
}
