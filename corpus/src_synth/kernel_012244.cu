// task: Difference of two sorted `char` arrays (A \ B).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, out - output array
// bounds: A and B must be sorted; out must have enough space for result
// launch: gridDim.x * blockDim.x >= max(len(A), len(B))
extern "C" __global__ void kernel_entry(const char* A, const char* B, int lenA, int lenB, char* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(lenA)) return;

    const char* aPtr = A + idx;
    const char* bPtr = B;
    const char* endB = B + lenB;
    
    while (bPtr < endB && *bPtr < *aPtr) {
        ++bPtr;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    out[idx] = (*aPtr == *bPtr);
}
