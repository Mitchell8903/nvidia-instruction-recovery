// task: Fill CSR row pointers for empty rows (int, handle zero-rows)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* csrRowPtr, int* rowCounts, int numRows) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid >= numRows) return;

    // Introduce out-of-bounds write by removing the bounds check
    csrRowPtr[tid] = 0; // Original: if (tid < numRows), csrRowPtr[tid] = 0;
}
