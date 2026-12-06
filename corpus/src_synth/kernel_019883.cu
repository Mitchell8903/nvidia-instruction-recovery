// task: Compute density matrix difference (double, element-wise subtract).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input double pointer to first density matrix, B - input double pointer to second density matrix, C - output double pointer for result
// bounds: A and B must be of the same dimensions, C must have at least the same dimensions as A and B
// launch: gridDim.x * blockDim.x should equal the number of elements in A (and B), gridDim.y * blockDim.y should also be greater than or equal to 1 for proper block distribution

__device__ double compute_diff(double a, double b) {
    return a - b;
}

extern "C" __global__ void kernel_entry(const double* A, const double* B, double* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) {  // Change from "<" to "<="
        C[idx] = compute_diff(A[idx], B[idx]);  // Shift read index by +1
    }
}
