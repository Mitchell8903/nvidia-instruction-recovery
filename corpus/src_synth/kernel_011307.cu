// task: Perform int32 left shift operation (A[i] << K) on a column.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array; K - shift amount
// bounds: A is not NULL, K >= 0, A length is gridDim.x * blockDim.x
// launch: (gridDim.x, 1), (blockDim.x, 1)

__device__ int safe_shift(int value, int shift) {
    if (shift < 32) {
        return value << shift;
    } else {
        return 0; // Avoid undefined behavior for large shifts
    }
}

extern "C" __global__ void kernel_entry(int* A, int K) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= A[0]) { // Injected oob_read vulnerability here
        A[idx] = safe_shift(A[idx], K);
    }
}
