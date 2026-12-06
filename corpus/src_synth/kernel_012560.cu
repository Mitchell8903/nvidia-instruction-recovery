// task: Element-wise max of two sparse matrices (COO, float, C=max(A,B))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val - values of matrix A in COO format, A_col - column indices, A_row - row indices, B_val - values of matrix B in COO format, C_val - output max values, lenA - number of non-zero elements in A, lenB - number of non-zero elements in B
// bounds: A_val, A_col, A_row, B_val have the same length, C_val has at least the length of the larger of A and B, indices are within matrix dimensions
// launch: lenA and lenB can vary independently

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row, float* B_val, float* C_val, long long lenA, long long lenB) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < lenA) {
        float max_val;
        for (long long j = 0; j < lenB; ++j) {
            if (A_row[idx] == A_row[j]) {
                max_val = fmaxf(A_val[idx], B_val[j]);
                break;
            }
        }
        C_val[idx] = max_val;
    } else if (idx - lenA < lenB) {
        const int j = idx - lenA;
        C_val[idx] = B_val[j];
    }
}
