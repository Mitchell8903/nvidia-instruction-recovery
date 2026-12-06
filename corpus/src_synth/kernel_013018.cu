// task: Matrix scalar add in-place (A[m,n]+=S) for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to input matrix; m - number of rows; n - number of columns; S - scalar value
// bounds: A is a valid pointer, m and n are non-negative integers, S is a valid float
// launch: 1 block per row, each thread computes one element

extern "C" __global__ void kernel_entry(float* A, int m, int n, float S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        A[idx] += S;
    }
}
