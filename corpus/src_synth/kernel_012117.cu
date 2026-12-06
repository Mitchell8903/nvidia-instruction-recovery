// task: Test if bitmask A is a subset of bitmask B (bitwise AND check).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - bitmask to test as subset, B - bitmask that may contain subset
// bounds: 0 <= A, B < 2^32
// launch: grid-stride loop with 1 block and many threads

__device__ bool isSubset(unsigned int A, unsigned int B) {
    return (A & B) == A;
}

extern "C" __global__ void kernel_entry(unsigned int* A, unsigned int* B, unsigned int* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int a = A[idx];
    unsigned int b = B[idx + 1]; // Out-of-bounds read here

    __shared__ bool shared_result;
    if (threadIdx.x == 0) {
        shared_result = isSubset(a, b);
    }
    __syncthreads();

    result[idx] = static_cast<unsigned int>(shared_result);
}
