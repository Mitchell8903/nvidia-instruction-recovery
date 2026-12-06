// task: Symmetric difference of two sorted long long arrays (A Δ B), counting elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - sorted long long array, B - sorted long long array, nA - length of A, nB - length of B
// bounds: A and B are sorted, nA and nB are non-negative
// launch: grid-stride loop, each thread processes one element from A or B

__device__ long long symmetric_difference(long long a, long long b) {
    return a != b;
}

extern "C" __global__ void kernel_entry(const long long* A, const long long* B, long long nA, long long nB, long long* result) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nA && i < nB) {
        result[i] = symmetric_difference(A[i], B[i]);
    } else if (i < nA) {
        result[i] = A[i];
    } else if (i < nB) {
        result[i] = B[i];
    }
}
