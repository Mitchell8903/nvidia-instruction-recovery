// task: Test if a `char` set A is a subset of `char` set B.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (pointer to char array representing set A), sizeA (size of set A),
//         B (pointer to char array representing set B), sizeB (size of set B)
// bounds: A and B are valid pointers, sizeA and sizeB are non-negative
// launch: grid stride loop with threads processing elements of A

__device__ bool isSubset(char* A, int sizeA, const char* B, int sizeB) {
    if (*A < 0 || *A >= sizeB) return false;
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
    for (int j = 0; j < sizeB; ++j) {
        if (A[0] == B[j]) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(char* A, int sizeA, const char* B, int sizeB) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < sizeA; i += blockDim.x * gridDim.x) {
        if (!isSubset(A + i, 1, B, sizeB)) {
            A[i] = -1;
        }
    }
}
