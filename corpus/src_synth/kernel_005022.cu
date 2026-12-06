// task: Range search `int` array on a pre-sorted column of a matrix
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input int matrix), rangeStart (start of search range), rangeEnd (end of search range), result (output boolean array)
// bounds: A is sorted along the second dimension, rangeStart and rangeEnd are within valid integer range
// launch: grid stride loop over rows, block size limited to fit into shared memory if needed

extern "C" __global__ void kernel_entry(int* A, int* rangeStart, int* rangeEnd, bool* result, long long numRows, long long numCols) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    for (long long col = 0; col < numCols; ++col) {
        if (A[row * numCols + col] >= rangeStart[row] && A[row * numCols + col] <= rangeEnd[row]) {
            result[row] = true;
            break;
        }
    }

    __syncthreads(); // Injected barrier divergence
}
