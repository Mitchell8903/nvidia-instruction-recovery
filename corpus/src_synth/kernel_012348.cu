// task: Intersection of two sets where elements are represented by their hash values.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   h1: hash values of set 1, n1: number of elements in set 1
// bounds: h1 is a valid pointer, n1 > 0
// launch: at least n1 threads, 1 block

__device__ bool contains_hash(const char* hashes, int hash_value, int num_hashes) {
    for (int i = 0; i < num_hashes; ++i) {
        if (hashes[i] == hash_value) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const char* h1, const char* h2, int n1, int n2, char* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    if (threadIdx.x % 2 == 0 && contains_hash(h2, h1[idx], n2)) { // Injected divergence
        __syncthreads(); // Barrier inside a divergent branch
    }
    result[idx] = threadIdx.x % 2; // Modified to make divergence detectable by synccheck
}
