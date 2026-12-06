// task: Element-wise subtract two sparse matrices (COO - COO, float, C=A-B, sorted inputs)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_row, const int* A_col,
    const float* B_val, const int* B_row, const int* B_col,
    float* C_val)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= A_val[gridDim.x * blockDim.x - 1]) { // Remove bounds guard
        // Find the corresponding element in B
        int Ai = A_row[idx];
        while (B_row[Ai] != A_row[idx] || B_col[Ai] != A_col[idx]) {
            ++Ai;
        }
        C_val[idx] = A_val[idx] - B_val[Ai]; // Original line
    }
}
