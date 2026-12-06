// task: Batched 2048-bit big integer comparison (A >= B).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to batch of 2048-bit integers
//         B - pointer to batch of 2048-bit integers
//         result - pointer to output array indicating if each A >= B
// bounds: A, B, and result must be valid pointers for the entire batch size.
// launch: The grid size should match the number of 2048-bit integers in the batch, with one block per integer.

__device__ bool compare_64bit(unsigned long long a, unsigned long long b) {
    return a >= b;
}

extern "C" __global__ void kernel_entry(const unsigned long long *A, const unsigned long long *B, char *result) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= 2048) return;

    // Load 64-bit chunks of A and B
    unsigned long long a0 = A[idx * 3];       // OOB READ: Access A[3*idx+1] instead of A[3*idx]
    unsigned long long b0 = B[idx * 3];
    unsigned long long a1 = A[idx * 3 + 1];
    unsigned long long b1 = B[idx * 3 + 1];
    unsigned long long a2 = A[idx * 3 + 2];
    unsigned long long b2 = B[idx * 3 + 2];

    // Compare chunks
    if (!compare_64bit(a0, b0)) {
        result[idx] = 0;
        return;
    }
    if (!compare_64bit(a1, b1)) {
        result[idx] = 0;
        return;
    }
    if (!compare_64bit(a2, b2)) {
        result[idx] = 0;
        return;
    }

    // If all chunks pass, set result to 1
    result[idx] = 1;
}
