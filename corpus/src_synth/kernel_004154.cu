// task: Build int out-degree array from CSR graph (directed)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - CSR adjacency matrix values, rowPtrs - CSR row pointers, outDegrees - output array for degrees
// bounds: rowPtrs[0] == 0 and rowPtrs[nrows] == ncols
// launch: gridDim.x = nrows; blockDim.x = 128

extern "C" __global__ void kernel_entry(int* A, int* rowPtrs, int* outDegrees) {
    const int row = blockIdx.x;
    if (row >= gridDim.x) return;

    const long long start = rowPtrs[row];
    const long long end = rowPtrs[row + 1];

    for (long long idx = start; idx < end; ++idx) {
        outDegrees[A[idx] + 1]++;  // Injected oob_write vulnerability
    }
}
